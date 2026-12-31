// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Mock fabric compile through the graph build session, for every base fabric config, and the stock fallback.
// Needs a mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH, or tt-run with a mock rank binding).

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <utility>
#include <vector>
#include <string>

#include <enchantum/enchantum.hpp>

#include <tt-metalium/execution/distributed.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>

#include <internal/fabric/inter_domain.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/axis_route_topology.hpp"
#include "tt_metal/fabric/graph/fabric_graph_inputs.hpp"
#include "tt_metal/fabric/graph/fabric_wiring_rules.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/graph/graph_fabric_build_session.hpp"
#include "tt_metal/fabric/builder/fabric_builder_config.hpp"

namespace tt::tt_fabric::graph {
namespace {

class GraphFabricMockTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") == nullptr) {
            GTEST_SKIP() << "needs a mock cluster: set TT_METAL_MOCK_CLUSTER_DESC_PATH, or run under tt-run with a "
                            "mock rank binding";
        }
        // TT_FABRIC_GRAPH_STOCK=1 runs the stock builder instead, for an A/B
        auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
        was_graph_ = rtoptions.get_fabric_graph_builder();
        rtoptions.set_fabric_graph_builder(std::getenv("TT_FABRIC_GRAPH_STOCK") == nullptr);
    }
    void TearDown() override {
        if (IsSkipped()) {
            return;
        }
        SetFabricConfig(FabricConfig::DISABLED);
        tt::tt_metal::MetalContext::instance().rtoptions().set_fabric_graph_builder(was_graph_);
    }

    bool was_graph_ = false;
};

class GraphFabricMockCompile : public GraphFabricMockTest, public ::testing::WithParamInterface<FabricConfig> {};

TEST_P(GraphFabricMockCompile, BuildsRoutersOnEveryChip) {
    SetFabricConfig(GetParam());
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));

    const auto& builder_context =
        tt::tt_metal::MetalContext::instance().get_control_plane().get_fabric_context().get_builder_context();
    for (const auto id : mesh->get_device_ids()) {
        EXPECT_GT(builder_context.get_num_fabric_initialized_routers(id), 0u) << "chip " << id;
    }
    mesh->close();
}

// Tensix mux and UDM fabrics aren't in the graph yet: the session falls back to the stock builder.
TEST_F(GraphFabricMockTest, TensixFabricsUseStockBuilder) {
    using namespace tt::tt_metal::distributed;
    const std::vector<std::pair<FabricTensixConfig, FabricUDMMode>> modes = {
        {FabricTensixConfig::DISABLED, FabricUDMMode::DISABLED},
        {FabricTensixConfig::MUX, FabricUDMMode::DISABLED},
        {FabricTensixConfig::UDM, FabricUDMMode::ENABLED}};
    for (const auto& [tensix, udm] : modes) {
        SetFabricConfig(
            FabricConfig::FABRIC_2D, FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE, std::nullopt, tensix, udm);
        auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
        auto& fabric_context = tt::tt_metal::MetalContext::instance().get_control_plane().get_fabric_context();
        const bool graph = tensix == FabricTensixConfig::DISABLED && std::getenv("TT_FABRIC_GRAPH_STOCK") == nullptr;
        EXPECT_EQ(GraphFabricBuildSession(fabric_context).uses_graph(), graph) << enchantum::to_string(tensix);
        for (const auto id : mesh->get_device_ids()) {
            EXPECT_GT(fabric_context.get_builder_context().get_num_fabric_initialized_routers(id), 0u)
                << enchantum::to_string(tensix) << " chip " << id;
        }
        mesh->close();
        SetFabricConfig(FabricConfig::DISABLED);
    }
}

// The session passes its deadlock checks on a torus, and had the rings to check: without any they pass vacuously.
TEST_F(GraphFabricMockTest, TorusRingsAreChecked) {
    SetFabricConfig(FabricConfig::FABRIC_2D_TORUS_XY);
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    bool wraps = false;
    for (const MeshId mesh : control_plane.get_mesh_graph().get_mesh_ids()) {
        wraps |= control_plane.axis_topology(mesh, 0)->wraps || control_plane.axis_topology(mesh, 1)->wraps;
    }
    EXPECT_EQ(GraphFabricBuildSession(control_plane.get_fabric_context()).num_rings() > 0, wraps);
}

// On a protected ring axis only a link inside the mesh runs deadlock avoidance: one that leaves the mesh or the domain,
// or a domain's VC2-only link, never does. Varies the link's capability on fixed directions, so it doesn't depend on
// which directions the mapper hands perimeter or VC2-only links.
TEST_F(GraphFabricMockTest, DeadlockAvoidanceOnlyOnRingLinks) {
    SetFabricConfig(FabricConfig::FABRIC_2D_TORUS_X);
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& fabric_context = control_plane.get_fabric_context();
    const FabricNodeId node(MeshId{0}, 0);
    for (const auto d :
         {eth_chan_directions::EAST,
          eth_chan_directions::WEST,
          eth_chan_directions::NORTH,
          eth_chan_directions::SOUTH}) {
        const bool ring_axis = d == eth_chan_directions::EAST || d == eth_chan_directions::WEST;
        EXPECT_EQ(
            fabric_context.router_needs_deadlock_avoidance(control_plane, node, d, EdgeCapability::INTRAMESH_CARDINAL),
            ring_axis)
            << enchantum::to_string(d);
        for (const auto capability :
             {EdgeCapability::INTERMESH, EdgeCapability::INTERDOMAIN, EdgeCapability::INTRADOMAIN}) {
            EXPECT_FALSE(fabric_context.router_needs_deadlock_avoidance(control_plane, node, d, capability))
                << enchantum::to_string(d) << " " << enchantum::to_string(capability);
        }
    }
    // Z is no axis outside an express mesh
    EXPECT_FALSE(fabric_context.axis_has_protected_ring(control_plane, node, eth_chan_directions::Z));
}

INSTANTIATE_TEST_SUITE_P(
    BaseFabricConfigs,
    GraphFabricMockCompile,
    ::testing::Values(
        FabricConfig::FABRIC_1D_NEIGHBOR_EXCHANGE,
        FabricConfig::FABRIC_1D,
        FabricConfig::FABRIC_1D_RING,
        FabricConfig::FABRIC_2D,
        FabricConfig::FABRIC_2D_TORUS_X,
        FabricConfig::FABRIC_2D_TORUS_Y,
        FabricConfig::FABRIC_2D_TORUS_XY),
    [](const auto& info) { return std::string(enchantum::to_string(info.param)); });

// One router's published layout: each channel's (base address, slots) per VC, and its host_rdma channel.
struct LayoutView {
    std::array<std::vector<std::pair<uint32_t, uint32_t>>, builder_config::MAX_NUM_VCS> senders;
    std::array<std::vector<std::pair<uint32_t, uint32_t>>, builder_config::MAX_NUM_VCS> receivers;
    std::optional<uint32_t> host_rdma_sender;
    bool operator==(const LayoutView&) const = default;
};

// Opens the whole mock system with host RDMA on, under the graph or the stock builder, and reads every router's layout.
std::map<std::pair<FabricNodeId, chan_id_t>, LayoutView> host_rdma_layouts(FabricConfig fabric, bool graph) {
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    rtoptions.set_fabric_graph_builder(graph);
    rtoptions.set_enable_fabric_host_rdma(true);
    SetFabricConfig(fabric);
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& builder_context = control_plane.get_fabric_context().get_builder_context();
    std::map<std::pair<FabricNodeId, chan_id_t>, LayoutView> layouts;
    for (const auto id : mesh->get_device_ids()) {
        const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(id);
        for (const auto& [chan, direction] : control_plane.get_active_fabric_eth_channels(node)) {
            const auto& layout = builder_context.get_router_channel_layout(node, chan);
            LayoutView view{.host_rdma_sender = layout.host_rdma_sender};
            for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
                for (const auto& ch : layout.senders[vc]) {
                    view.senders[vc].emplace_back(ch.base_address, ch.num_slots);
                }
                for (const auto& ch : layout.receivers[vc]) {
                    view.receivers[vc].emplace_back(ch.base_address, ch.num_slots);
                }
            }
            layouts.emplace(std::make_pair(node, chan), std::move(view));
        }
    }
    mesh->close();
    SetFabricConfig(FabricConfig::DISABLED);
    return layouts;
}

class GraphFabricHostRdma : public GraphFabricMockTest, public ::testing::WithParamInterface<FabricConfig> {
protected:
    // skips before GraphFabricMockTest sets anything up: its TearDown restores nothing for a skipped test
    void SetUp() override {
        if (std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") != nullptr &&
            tt::tt_metal::MetalContext::instance().hal().get_arch() != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "host RDMA is Blackhole only";
        }
        GraphFabricMockTest::SetUp();
    }
    void TearDown() override {
        if (!IsSkipped()) {
            tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_host_rdma(false);
        }
        GraphFabricMockTest::TearDown();
    }
};

// With host RDMA on, the graph builder lays out every router as the stock builder does, host_rdma channel included.
TEST_P(GraphFabricHostRdma, MatchesStockBuilder) {
    const auto stock = host_rdma_layouts(GetParam(), /*graph=*/false);
    const auto graph = host_rdma_layouts(GetParam(), /*graph=*/true);
    ASSERT_FALSE(stock.empty());
    EXPECT_EQ(graph.size(), stock.size());
    for (const auto& [key, want] : stock) {
        const auto it = graph.find(key);
        ASSERT_NE(it, graph.end()) << key.first << " chan " << int(key.second) << ": no graph-built router";
        EXPECT_TRUE(want.host_rdma_sender.has_value()) << key.first << " chan " << int(key.second);
        EXPECT_TRUE(it->second == want) << key.first << " chan " << int(key.second);
    }
}

// a mesh, and a torus wrapping both axes (ring entries)
INSTANTIATE_TEST_SUITE_P(
    MeshFabricConfigs,
    GraphFabricHostRdma,
    ::testing::Values(FabricConfig::FABRIC_2D, FabricConfig::FABRIC_2D_TORUS_XY),
    [](const auto& info) { return std::string(enchantum::to_string(info.param)); });

class GraphFabricInterDomain : public ::testing::Test {
protected:
    void SetUp() override {
        if (std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") == nullptr) {
            GTEST_SKIP() << "no mock cluster set";
        }
        auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
        rtoptions.set_fabric_graph_builder(true);
        rtoptions.set_fabric_inter_domain(true);
    }
    void TearDown() override {
        SetFabricConfig(FabricConfig::DISABLED);
        auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
        rtoptions.set_fabric_inter_domain(false);
        rtoptions.set_enable_fabric_host_rdma(false);
        rtoptions.set_fabric_graph_builder(std::getenv("TT_FABRIC_GRAPH_STOCK") == nullptr);
    }
};

// TT_INTER_DOMAIN_FABRIC: FABRIC_2D by default, or a torus. TT_FABRIC_ROUTING_PLANES=<n> routes on fewer planes than
// there are links (scenario 3's split side).
void set_inter_domain_fabric_config() {
    const char* fabric_env = std::getenv("TT_INTER_DOMAIN_FABRIC");
    const auto fabric = enchantum::cast<FabricConfig>(fabric_env ? fabric_env : "FABRIC_2D");
    ASSERT_TRUE(fabric.has_value()) << "unknown TT_INTER_DOMAIN_FABRIC " << fabric_env;
    const char* planes = std::getenv("TT_FABRIC_ROUTING_PLANES");
    SetFabricConfig(
        *fabric,
        FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE,
        planes ? std::optional<uint8_t>(static_cast<uint8_t>(std::stoul(planes))) : std::nullopt);
}

TEST_F(GraphFabricInterDomain, PerimeterLeavesTheDomain) {
    ASSERT_NO_FATAL_FAILURE(set_inter_domain_fabric_config());
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));

    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto links = unused_links(
        control_plane,
        tt::tt_metal::MetalContext::instance().get_cluster(),
        rtoptions.has_factory_system_descriptor_path() ? rtoptions.get_factory_system_descriptor_path() : "");
    const auto ports = perimeter_ports(links, ports_from_mesh_graph(mesh_graph, {}), mesh_graph, Topology::Mesh);

    size_t leaving = 0;
    for (const auto& l : links) {
        leaving += !l.peer_in_domain;
        for (const auto& [chan, direction] : control_plane.get_active_fabric_eth_channels(l.node)) {
            EXPECT_NE(chan, l.chan) << l.node << " chan " << int(l.chan) << " is a fabric channel";
        }
    }
    EXPECT_EQ(ports.size(), leaving);
    for (const auto& p : ports) {
        const auto it = std::find_if(
            links.begin(), links.end(), [&](const UnusedLink& l) { return l.node == p.node && l.chan == p.eth_chan; });
        ASSERT_NE(it, links.end());
        EXPECT_FALSE(it->peer_in_domain);
    }
    const auto untrained = std::count_if(ports.begin(), ports.end(), [](const auto& p) { return !p.link_trained; });
    std::cout << links.size() << " unused links, " << ports.size() << " perimeter ports, " << untrained << " untrained"
              << std::endl;
    if (const char* expect = std::getenv("TT_FABRIC_EXPECT_PERIMETER")) {
        EXPECT_EQ(ports.size(), std::stoul(expect));
    }
    if (const char* expect = std::getenv("TT_FABRIC_EXPECT_UNTRAINED")) {
        EXPECT_EQ(untrained, std::stol(expect));
    }

    const auto api_ports = internal::get_inter_domain_ports(*mesh);
    EXPECT_EQ(api_ports.size(), ports.size());
    // every routed port on a plane the domain routes on owns it
    std::map<uint32_t, std::pair<size_t, size_t>> owned_by_plane;  // plane -> (routed, owning)
    for (const auto& port : api_ports) {
        if (port.has_router) {
            auto& [routed, owning] = owned_by_plane[port.plane];
            ++routed;
            owning += port.owns_plane;
        }
    }
    for (const auto& [plane, counts] : owned_by_plane) {
        std::cout << "plane " << plane << ": " << counts.first << " routed ports, " << counts.second << " own it"
                  << std::endl;
    }
    if (const auto it = owned_by_plane.find(0); it != owned_by_plane.end()) {
        EXPECT_EQ(it->second.second, it->second.first) << "a routed port on plane 0 owns no plane";
    }
    // every live perimeter port gets a router, on Z (an interior chip, or any chip of a wrapped axis) as on a cardinal
    size_t z_routers = 0;
    for (const auto& port : api_ports) {
        if (port.link_trained) {
            EXPECT_TRUE(port.has_router) << port.node << " chan " << int(port.eth_chan) << " has no router";
        }
        if (!port.has_router) {
            continue;
        }
        z_routers += port.direction == RoutingDirection::Z;
        const auto md = internal::get_inter_domain_metadata(port, 1);
        EXPECT_NE(md.vc2_receiver_channel_addr, 0u) << port.node << " chan " << int(port.eth_chan);
        EXPECT_GT(md.vc2_receiver_channel_slots, 0u);
    }
    std::cout << z_routers << " inter-domain routers on Z" << std::endl;
    mesh->close();
}

// With host RDMA on, a perimeter router has a host_rdma channel, VC0's last, unless it relays a down link or takes a
// relay or a split (its relay sender takes that place). The control plane hands out its connection, facing the port's
// direction, and refuses one for a router without the channel.
TEST_F(GraphFabricInterDomain, HostRdmaChannels) {
    tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_host_rdma(true);
    ASSERT_NO_FATAL_FAILURE(set_inter_domain_fabric_config());
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& builder_context = control_plane.get_fabric_context().get_builder_context();
    size_t with = 0;
    for (const auto& port : internal::get_inter_domain_ports(*mesh)) {
        if (!port.has_router) {
            continue;
        }
        const auto& layout = builder_context.get_router_channel_layout(port.node, port.eth_chan);
        if (!port.link_trained || port.split_owner_chan.has_value()) {
            EXPECT_FALSE(layout.host_rdma_sender.has_value()) << port.node << " chan " << int(port.eth_chan);
        }
        if (layout.host_rdma_sender.has_value()) {
            ++with;
            EXPECT_EQ(*layout.host_rdma_sender + 1, layout.senders[0].size())
                << port.node << " chan " << int(port.eth_chan);
            EXPECT_EQ(
                control_plane.get_host_rdma_connection_info(port.node, port.eth_chan).edm_direction,
                control_plane.routing_direction_to_eth_direction(port.direction))
                << port.node << " chan " << int(port.eth_chan);
        } else {
            EXPECT_THAT(
                [&] { control_plane.get_host_rdma_connection_info(port.node, port.eth_chan); },
                ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("has no host_rdma channel")))
                << port.node << " chan " << int(port.eth_chan);
        }
    }
    EXPECT_GT(with, 0u);
    mesh->close();
}

TEST_F(GraphFabricInterDomain, LeavesOutOnlyCoresThatLeadOutOfTheJob) {
    ASSERT_NO_FATAL_FAILURE(set_inter_domain_fabric_config());
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& links_inside = cluster.get_ethernet_connections();

    size_t inside = 0, outside = 0;
    for (const ChipId chip : cluster.all_chip_ids()) {
        const auto active = control_plane.get_active_ethernet_cores(chip);
        const auto inactive = control_plane.get_inactive_ethernet_cores(chip);
        for (const auto& core : active) {
            const auto channel = cluster.get_soc_desc(chip).logical_eth_core_to_chan_map.at(core);
            // Fabric between domains routes over the outward links, so none may be left out.
            rtoptions.set_fabric_inter_domain(true);
            EXPECT_FALSE(control_plane.ethernet_core_leads_out_of_job(chip, core));
            rtoptions.set_fabric_inter_domain(false);
            const bool leads_out = control_plane.ethernet_core_leads_out_of_job(chip, core);
            EXPECT_NE(leads_out, links_inside.contains(chip) && links_inside.at(chip).contains(channel))
                << "chip " << chip << " core " << core.str();
            (leads_out ? outside : inside)++;

            control_plane.leave_out_ethernet_core(chip, core);
            auto others = active;
            others.erase(core);
            EXPECT_EQ(control_plane.get_active_ethernet_cores(chip), others);
            EXPECT_EQ(control_plane.get_inactive_ethernet_cores(chip), inactive);
            control_plane.clear_left_out_ethernet_cores(chip);
            EXPECT_EQ(control_plane.get_active_ethernet_cores(chip), active);
        }
    }
    EXPECT_GT(inside, 0u);
    EXPECT_GT(outside, 0u);
}

}  // namespace
}  // namespace tt::tt_fabric::graph
