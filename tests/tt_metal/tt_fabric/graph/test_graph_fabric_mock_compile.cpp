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
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>
#include <string>

#include <unistd.h>

#include <enchantum/enchantum.hpp>
#include <yaml-cpp/yaml.h>

#include <tt-metalium/execution/distributed.hpp>
#include "tt_metal/fabric/channel_trimming_export.hpp"
#include "tt_metal/fabric/channel_trimming_io.hpp"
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
#include "tt_metal/fabric/fabric_host_utils.hpp"
#include "tt_metal/fabric/graph/graph_fabric_build_session.hpp"
#include "tt_metal/fabric/fabric_vc2_connection.hpp"
#include <tt-metalium/workload/legacy/host_api.hpp>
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

struct BuiltRouter {
    FabricNodeId node;
    chan_id_t chan = 0;
    const RouterChannelLayout* layout = nullptr;
    std::string name() const { return fmt::format("{} channel {}", node, chan); }
};

// Every router the launch built on the mesh's chips, perimeter and VC2-only ones included
std::vector<BuiltRouter> built_routers(const tt::tt_metal::distributed::MeshDevice& mesh) {
    auto& context = tt::tt_metal::MetalContext::instance();
    const auto& control_plane = context.get_control_plane();
    const auto& builder = control_plane.get_fabric_context().get_builder_context();
    std::vector<BuiltRouter> out;
    for (const auto id : mesh.get_device_ids()) {
        const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(id);
        const auto channels = context.get_cluster().get_soc_desc(id).get_num_eth_channels();
        for (chan_id_t chan = 0; chan < channels; ++chan) {
            if (const auto* layout = builder.find_router_channel_layout(node, chan)) {
                out.push_back({node, chan, layout});
            }
        }
    }
    return out;
}

// Every built router's layout as text
std::vector<std::string> snapshot(const tt::tt_metal::distributed::MeshDevice& mesh) {
    std::vector<std::string> out;
    for (const auto& r : built_routers(mesh)) {
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            for (const auto* bank : {&r.layout->senders[vc], &r.layout->receivers[vc]}) {
                for (const auto& c : *bank) {
                    out.push_back(fmt::format(
                        "{} vc{} {} base {:#x} slots {} register {}",
                        r.name(),
                        vc,
                        bank == &r.layout->senders[vc] ? "sender" : "receiver",
                        c.base_address,
                        c.num_slots,
                        c.credit_register));
                }
            }
        }
    }
    return out;
}

// The fabric being built sizes its channels per router; call after SetFabricConfig
bool sizes_channels_per_router() {
    return tt::tt_metal::MetalContext::instance().get_control_plane().get_fabric_context().sizes_channels_per_router();
}

// Opens the whole mock system as `set_fabric` sets the fabric up, records the snapshot, and closes it again.
std::vector<std::string> build_and_snapshot(
    const std::function<void()>& set_fabric, const std::function<void()>& while_up = [] {}) {
    set_fabric();
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    auto lines = snapshot(*mesh);
    while_up();
    mesh->close();
    SetFabricConfig(FabricConfig::DISABLED);
    return lines;
}

// Two builds of one fabric lay out every router identically.
void expect_builds_repeat(const std::function<void()>& set_fabric) {
    set_fabric();
    if (!sizes_channels_per_router()) {
        GTEST_SKIP() << "the stock allocator sizes this fabric's channels";
    }
    const auto first = build_and_snapshot(set_fabric);
    const auto second = build_and_snapshot(set_fabric);
    ASSERT_FALSE(first.empty());
    ASSERT_EQ(first.size(), second.size());
    for (size_t i = 0; i < first.size(); ++i) {
        ASSERT_EQ(first[i], second[i]) << "line " << i;
    }
}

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

// An 8 KB maximum payload: fewer slots than the default payload gives.
class GraphFabricMock8KbPayload : public GraphFabricMockTest, public ::testing::WithParamInterface<FabricConfig> {};

TEST_P(GraphFabricMock8KbPayload, BuildsRoutersOnEveryChip) {
    using namespace tt::tt_metal::distributed;
    SetFabricConfig(
        GetParam(),
        FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        std::nullopt,
        FabricTensixConfig::DISABLED,
        FabricUDMMode::DISABLED,
        FabricManagerMode::DEFAULT,
        FabricRouterConfig{.max_packet_payload_size_bytes = 8192});
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    auto& fabric_context = tt::tt_metal::MetalContext::instance().get_control_plane().get_fabric_context();
    EXPECT_EQ(fabric_context.get_fabric_max_payload_size_bytes(), 8192u);
    for (const auto id : mesh->get_device_ids()) {
        EXPECT_GT(fabric_context.get_builder_context().get_num_fabric_initialized_routers(id), 0u) << "chip " << id;
    }
    mesh->close();
}

INSTANTIATE_TEST_SUITE_P(
    Kb8,
    GraphFabricMock8KbPayload,
    ::testing::Values(FabricConfig::FABRIC_1D, FabricConfig::FABRIC_2D),
    [](const auto& info) { return std::string(enchantum::to_string(info.param)); });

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

TEST_F(GraphFabricMockTest, BuildsRepeat) {
    expect_builds_repeat([] { SetFabricConfig(FabricConfig::FABRIC_2D); });
}

// Every router of the running fabric, as a capture names it
std::map<std::pair<ChipId, chan_id_t>, CapturedRouter> captured_routers() {
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    std::map<std::pair<ChipId, chan_id_t>, CapturedRouter> out;
    for (const MeshId mesh : control_plane.get_local_mesh_id_bindings()) {
        for (const auto& coord : control_plane.get_coord_range(mesh, MeshScope::LOCAL)) {
            const FabricNodeId node(mesh, control_plane.get_mesh_graph().coordinate_to_chip(mesh, coord));
            for (const auto& [chan, facing] : control_plane.get_active_fabric_eth_channels(node)) {
                out.emplace(
                    std::pair{control_plane.get_physical_chip_id_from_fabric_node_id(node), chan},
                    captured_router_of(control_plane.get_fabric_context(), control_plane, node, chan, facing));
            }
        }
    }
    return out;
}

class GraphFabricTrimming : public GraphFabricMockTest, public ::testing::WithParamInterface<FabricConfig> {
protected:
    using Routers = std::map<std::pair<ChipId, chan_id_t>, CapturedRouter>;

    void SetUp() override {
        GraphFabricMockTest::SetUp();
        if (!IsSkipped() && (!rtoptions().get_fabric_graph_builder() ||
                             tt::tt_metal::MetalContext::instance().hal().get_arch() != tt::ARCH::BLACKHOLE)) {
            GTEST_SKIP() << "the stock allocator sizes this fabric's channels";
        }
        profile_ = std::filesystem::path(::testing::TempDir()) / fmt::format("trimming_profile_{}.yaml", ::getpid());
    }
    void TearDown() override {
        rtoptions().set_fabric_trimming_profile_path("");
        rtoptions().set_enable_channel_trimming_capture(false);
        std::filesystem::remove(profile_);
        GraphFabricMockTest::TearDown();
    }
    static llrt::RunTimeOptions& rtoptions() { return tt::tt_metal::MetalContext::instance().rtoptions(); }

    // The routers a capture build of the fabric names, with the graph builder on or off
    Routers capture(bool graph) {
        rtoptions().set_enable_channel_trimming_capture(true);
        rtoptions().set_fabric_graph_builder(graph);
        Routers routers;
        build_and_snapshot([&] { SetFabricConfig(GetParam()); }, [&] { routers = captured_routers(); });
        rtoptions().set_enable_channel_trimming_capture(false);
        rtoptions().set_fabric_graph_builder(true);
        return routers;
    }
    // A profile in which the senders `uses` picks were used
    using Uses = std::function<bool(const CapturedRouter&, const CapturedSender&)>;
    void write_profile(const Routers& routers, const Uses& uses) {
        YAML::Emitter out;
        out << YAML::BeginMap << YAML::Key << "channel_trimming_capture" << YAML::Value << YAML::BeginMap;
        std::optional<ChipId> open;
        for (const auto& [at, router] : routers) {
            if (open != at.first) {
                if (open) {
                    out << YAML::EndMap;
                }
                open = at.first;
                out << YAML::Key << fmt::format("chip_{}", at.first) << YAML::Value << YAML::BeginMap;
            }
            ChannelTrimmingOverrides row;
            for (const auto& s : router.senders) {
                if (uses(router, s)) {
                    row.sender_channel_used_bitfield_by_vc |= 1u << s.channel;
                    row.sender_channel_max_packet_size_seen_bytes_by_vc[s.channel] = 4096;
                }
            }
            row.receiver_channel_data_forwarded_bitfield_by_vc = 0b11;
            row.sender_channel_forwarded_to_bitfield_by_vc = {1, 1};
            row.used_noc_send_type_by_vc_bitfield = {1, 1};
            out << YAML::Key << fmt::format("eth_channel_{}", at.second) << YAML::Value << YAML::BeginMap;
            emit_captured_router(out, row, router, "NORTH");
            out << YAML::EndMap;
        }
        out << YAML::EndMap << YAML::EndMap << YAML::EndMap;
        std::ofstream(profile_) << out.c_str();
        rtoptions().set_fabric_trimming_profile_path(profile_.string());
    }

    std::filesystem::path profile_;
};

// A capture names each router and sender the same whether the stock builder or the graph sized it, so either fabric's
// capture trims the other. The graph has fewer senders: the turns no route takes are not there.
TEST_P(GraphFabricTrimming, CapturesNameChannelsAlikeInBothLayouts) {
    const auto graph = capture(true);
    const auto stock = capture(false);
    ASSERT_FALSE(graph.empty());
    ASSERT_EQ(graph.size(), stock.size());
    for (const auto& [at, router] : graph) {
        const auto& other = stock.at(at);
        EXPECT_EQ(router.router, other.router);
        for (const auto& s : router.senders) {
            EXPECT_TRUE(std::any_of(
                other.senders.begin(),
                other.senders.end(),
                [&](const auto& o) { return o.name == s.name && o.id == s.id; }))
                << router.router << " " << s.name << " id " << s.id;
        }
    }
}

// A stock-sized capture that used every turn a route takes changes no channel, slot or address. With one turn unused on
// every router that has it, exactly those senders are gone and the routers that lost one give its slots to the rest.
// So too with no VC0 turn used at all: a router between meshes then keeps one sender, while what it receives still
// crosses onto VC1 (the build refuses a router that would not forward it). Every kernel compiles.
TEST_P(GraphFabricTrimming, TrimsExactlyTheUnusedSenders) {
    const auto set_fabric = [] { SetFabricConfig(GetParam()); };
    const auto stock = capture(/*graph=*/false);
    const auto graph = capture(/*graph=*/true);
    std::set<std::string> routed;
    for (const auto& [at, router] : graph) {
        for (const auto& s : router.senders) {
            routed.insert(router.router + s.name);
        }
    }
    const auto used = [&](const CapturedRouter& r, const CapturedSender& s) {
        return routed.contains(r.router + s.name);
    };
    // 1D has one forwarding sender per router: the E-facing ones go. 2D: the turn from S on either VC, wherever a
    // router has it.
    const auto one_turn = [&](const CapturedRouter& r, const CapturedSender& s) {
        return used(r, s) && (s.name == "vc0/fwd<S" || s.name == "vc1/fwd<S" ||
                              (s.name == "vc0/fwd" && r.router.find(".E.") != std::string::npos));
    };
    const auto all_vc0 = [&](const CapturedRouter& r, const CapturedSender& s) {
        return used(r, s) && s.name.starts_with("vc0/fwd");
    };

    // by router: its senders, and the slots of its worker channel
    std::map<std::string, std::pair<size_t, size_t>> whole;
    const auto record = [](auto& into) {
        return [&into] {
            const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
            const auto& builder = control_plane.get_fabric_context().get_builder_context();
            for (const auto& [at, router] : captured_routers()) {
                const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(at.first);
                const auto& layout = builder.get_router_channel_layout(node, at.second);
                into[router.router] = {
                    layout.senders[0].size() + layout.senders[1].size(), layout.senders[0].at(0).num_slots};
            }
        };
    };
    const auto untrimmed = build_and_snapshot(set_fabric, record(whole));
    write_profile(stock, used);
    EXPECT_EQ(build_and_snapshot(set_fabric), untrimmed);

    for (const Uses& dropped : {Uses(one_turn), Uses(all_vc0)}) {
        std::map<std::string, std::pair<size_t, size_t>> trimmed;
        write_profile(stock, [&](const auto& r, const auto& s) { return used(r, s) && !dropped(r, s); });
        build_and_snapshot(set_fabric, record(trimmed));
        ASSERT_EQ(trimmed.size(), whole.size());
        size_t lost = 0;
        size_t deeper = 0;
        for (const auto& [at, router] : graph) {
            const size_t gone = std::count_if(
                router.senders.begin(), router.senders.end(), [&](const auto& s) { return dropped(router, s); });
            EXPECT_EQ(trimmed.at(router.router).first, whole.at(router.router).first - gone) << router.router;
            EXPECT_GE(trimmed.at(router.router).second, whole.at(router.router).second) << router.router;
            lost += gone;
            deeper += trimmed.at(router.router).second > whole.at(router.router).second;
        }
        EXPECT_GT(lost, 0u);
        EXPECT_GT(deeper, 0u);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Trimmed,
    GraphFabricTrimming,
    ::testing::Values(
        FabricConfig::FABRIC_1D,
        FabricConfig::FABRIC_1D_RING,
        FabricConfig::FABRIC_2D,
        FabricConfig::FABRIC_2D_TORUS_XY),
    [](const auto& info) { return std::string(enchantum::to_string(info.param)); });

// The worker tables a launch would write hold each router's worker channel as its layout has it. Mock: computed, never
// written.
TEST_F(GraphFabricMockTest, WorkerTablesAreTheLayouts) {
    SetFabricConfig(FabricConfig::FABRIC_2D);
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& builder = control_plane.get_fabric_context().get_builder_context();
    size_t entries = 0;
    for (const auto& tables : control_plane.compute_worker_connection_tables()) {
        for (uint32_t chan = 0; chan < tensix_fabric_connections_l1_info_t::MAX_FABRIC_ENDPOINTS; ++chan) {
            if (((tables.worker.valid_connections_mask >> chan) & 1u) == 0) {
                continue;
            }
            const auto& layout = builder.get_router_channel_layout(tables.node, chan);
            ASSERT_TRUE(layout.worker_sender.has_value()) << tables.node << " channel " << chan;
            const auto& worker = layout.senders[0].at(*layout.worker_sender);
            const auto& info = tables.worker.read_only[chan];
            EXPECT_EQ(info.worker_free_slots_stream_id, worker.credit_register) << tables.node << " channel " << chan;
            EXPECT_EQ(info.edm_buffer_base_addr, worker.base_address) << tables.node << " channel " << chan;
            EXPECT_EQ(info.num_buffers_per_channel, worker.num_slots) << tables.node << " channel " << chan;
            ++entries;
        }
    }
    EXPECT_GT(entries, 0u);
    mesh->close();
}

// A fabric mux takes its router's worker-channel depth at compile time, or from its connection where the compile-time
// depth is 0. One mux config serves every router, so a non-zero depth must be every router's.
TEST_F(GraphFabricMockTest, MuxRingsByItsRoutersWorkerDepth) {
    SetFabricConfig(FabricConfig::FABRIC_2D);
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& builder = control_plane.get_fabric_context().get_builder_context();
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const tt::tt_fabric::FabricMuxConfig mux(
        *mesh,
        1,
        1,
        8,
        8,
        builder.get_fabric_router_config().channel_buffer_size_bytes,
        hal.get_dev_addr(
            tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED));
    constexpr size_t kNumEdmBuffersArg = 13;  // tt_fabric_mux.cpp: NUM_EDM_BUFFERS = get_compile_time_arg_val(13)
    const auto worker_ct = mux.get_fabric_mux_compile_time_args();
    const auto relay_ct = mux.get_fabric_mux_compile_time_args_for_relay_mux();
    ASSERT_GT(worker_ct.size(), kNumEdmBuffersArg);
    ASSERT_GT(relay_ct.size(), kNumEdmBuffersArg);
    std::set<uint32_t> router_depths;
    for (const auto& tables : control_plane.compute_worker_connection_tables()) {
        for (uint32_t chan = 0; chan < tensix_fabric_connections_l1_info_t::MAX_FABRIC_ENDPOINTS; ++chan) {
            if (((tables.worker.valid_connections_mask >> chan) & 1u) != 0) {
                router_depths.insert(tables.worker.read_only[chan].num_buffers_per_channel);
            }
        }
    }
    EXPECT_FALSE(router_depths.empty());
    for (const uint32_t depth : {worker_ct[kNumEdmBuffersArg], relay_ct[kNumEdmBuffersArg]}) {
        if (depth != 0) {
            EXPECT_EQ(router_depths, std::set<uint32_t>{depth});
        }
    }
    mesh->close();
}

// A VC2 worker's connection names its router's VC2 worker channel as the router's kernel runs it: its layout's base and
// slots, the bookkeeping words of its channel index, and the free-slots register the worker adapter writes. Needs
// TT_METAL_ENABLE_FABRIC_VC2=1.
TEST_F(GraphFabricMockTest, Vc2WorkerConnectionIsTheLayouts) {
    SetFabricConfig(FabricConfig::FABRIC_2D);
    if (!sizes_channels_per_router()) {
        GTEST_SKIP() << "the stock allocator sizes this fabric's channels";
    }
    if (!tt::tt_metal::MetalContext::instance()
             .get_control_plane()
             .get_fabric_context()
             .get_builder_context()
             .requires_vc2()) {
        GTEST_SKIP() << "needs TT_METAL_ENABLE_FABRIC_VC2=1";
    }
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& fabric_context = control_plane.get_fabric_context();
    const auto& builder = fabric_context.get_builder_context();
    const auto& config = builder.get_fabric_router_config();
    size_t checked = 0;
    for (const auto id : mesh->get_device_ids()) {
        const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(id);
        for (const auto dir : {RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W}) {
            const auto neighbors = control_plane.get_chip_neighbors(node, dir);
            const auto mesh_neighbors = neighbors.find(node.mesh_id);
            if (mesh_neighbors == neighbors.end() || mesh_neighbors->second.empty()) {
                continue;
            }
            const FabricNodeId dst(node.mesh_id, mesh_neighbors->second.front());
            const auto chans = control_plane.get_active_fabric_eth_channels_in_direction(node, dir);
            for (uint32_t link = 0; link < chans.size(); ++link) {
                const auto& layout = builder.get_router_channel_layout(node, chans[link]);
                const auto& vc2 = layout.senders[2];
                if (vc2.empty()) {
                    continue;
                }
                const size_t channel = layout.senders[0].size() + layout.senders[1].size();
                auto program = tt::tt_metal::CreateProgram(*mesh);
                std::vector<uint32_t> args;
                append_fabric_vc2_connection_rt_args(fabric_context, node, dst, link, program, {0, 0}, args);
                ASSERT_GE(args.size(), 7u);
                // append_worker_to_fabric_edm_sender_rt_args: direction, noc xy, base, slots, l1 sem, handshake, info
                SCOPED_TRACE(fmt::format("{} channel {}", node, chans[link]));
                EXPECT_EQ(args[2], vc2[0].base_address);
                EXPECT_EQ(args[3], vc2[0].num_slots);
                EXPECT_EQ(args[4], config.sender_channels_local_flow_control_semaphore_address.at(channel));
                EXPECT_EQ(args[5], config.sender_channels_connection_semaphore_address.at(channel));
                EXPECT_EQ(args[6], config.sender_channels_worker_conn_info_base_address.at(channel));
                EXPECT_EQ(
                    vc2[0].credit_register, StreamRegAssignments::IncrementOnWrite::vc2_sender_free_slots_stream_id);
                ++checked;
            }
        }
    }
    EXPECT_GT(checked, 0u);
    mesh->close();
}

// An Ethernet-core worker's connection (the non-Tensix branch of append_fabric_connection_rt_args) names the same
// channel of the same router as the Tensix workers' table.
TEST_F(GraphFabricMockTest, EthCoreWorkerConnectionIsTheTensixOne) {
    SetFabricConfig(FabricConfig::FABRIC_2D);
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& fabric_context = control_plane.get_fabric_context();
    size_t checked = 0;
    for (const auto id : mesh->get_device_ids()) {
        const auto src = control_plane.get_fabric_node_id_from_physical_chip_id(id);
        for (const auto dir : {RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W}) {
            const auto neighbors = control_plane.get_chip_neighbors(src, dir);
            const auto it = neighbors.find(src.mesh_id);
            if (it == neighbors.end() || it->second.empty()) {
                continue;
            }
            const auto chan = control_plane.get_active_fabric_eth_channels_in_direction(src, dir).at(0);
            auto program = tt::tt_metal::CreateProgram(*mesh);
            std::vector<uint32_t> args;
            append_fabric_connection_rt_args(
                fabric_context,
                src,
                FabricNodeId(src.mesh_id, it->second.front()),
                0,
                program,
                {0, 0},
                args,
                CoreType::ETH);
            ASSERT_GE(args.size(), 7u);
            // append_worker_to_fabric_edm_sender_rt_args: direction, noc xy, base, slots, l1 sem, handshake, info
            const auto want = control_plane.get_worker_connection_info(src, chan);
            EXPECT_EQ(args[2], want.edm_buffer_base_addr) << src << " channel " << int(chan);
            EXPECT_EQ(args[3], want.num_buffers_per_channel) << src << " channel " << int(chan);
            EXPECT_EQ(args[5], want.edm_connection_handshake_addr) << src << " channel " << int(chan);
            EXPECT_EQ(args[6], want.edm_worker_location_info_addr) << src << " channel " << int(chan);
            ++checked;
        }
    }
    EXPECT_GT(checked, 0u);
    mesh->close();
}

// Opens the whole mock system with host RDMA on, under the graph or the stock builder: every router as a capture names
// it, for the routers whose layout has a host RDMA channel.
std::map<std::pair<ChipId, chan_id_t>, CapturedRouter> host_rdma_routers(FabricConfig fabric, bool graph) {
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    rtoptions.set_fabric_graph_builder(graph);
    rtoptions.set_enable_fabric_host_rdma(true);
    std::map<std::pair<ChipId, chan_id_t>, CapturedRouter> routers;
    build_and_snapshot(
        [&] { SetFabricConfig(fabric); },
        [&] {
            const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
            const auto& builder = control_plane.get_fabric_context().get_builder_context();
            routers = captured_routers();
            std::erase_if(routers, [&](const auto& r) {
                const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(r.first.first);
                return !builder.get_router_channel_layout(node, r.first.second).host_rdma_sender.has_value();
            });
        });
    return routers;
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

// The routers with a host RDMA channel are the stock builder's, and a trimming capture names the channel alike.
TEST_P(GraphFabricHostRdma, HasTheStockBuildersChannel) {
    const auto stock = host_rdma_routers(GetParam(), /*graph=*/false);
    const auto graph = host_rdma_routers(GetParam(), /*graph=*/true);
    ASSERT_FALSE(stock.empty());
    EXPECT_EQ(graph.size(), stock.size());
    const auto channel_of = [](const CapturedRouter& r) {
        std::vector<std::pair<std::string, uint32_t>> found;
        for (const auto& s : r.senders) {
            if (s.name.find("host_rdma") != std::string::npos) {
                found.emplace_back(s.name, s.id);
            }
        }
        return found;
    };
    for (const auto& [at, want] : stock) {
        const auto it = graph.find(at);
        ASSERT_NE(it, graph.end()) << want.router << ": no graph-built host RDMA channel";
        EXPECT_EQ(it->second.router, want.router);
        EXPECT_EQ(channel_of(want).size(), 1u) << want.router;
        EXPECT_EQ(channel_of(it->second), channel_of(want)) << want.router;
    }
}

// a mesh, and a torus wrapping both axes (ring entries)
INSTANTIATE_TEST_SUITE_P(
    MeshFabricConfigs,
    GraphFabricHostRdma,
    ::testing::Values(FabricConfig::FABRIC_2D, FabricConfig::FABRIC_2D_TORUS_XY),
    [](const auto& info) { return std::string(enchantum::to_string(info.param)); });

// The control plane hands out each router's host RDMA channel as its layout has it, and refuses a router without one.
TEST_F(GraphFabricMockTest, HostRdmaConnectionIsTheLayouts) {
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    rtoptions.set_enable_fabric_host_rdma(true);
    SetFabricConfig(FabricConfig::FABRIC_2D);
    if (!sizes_channels_per_router()) {
        rtoptions.set_enable_fabric_host_rdma(false);
        GTEST_SKIP() << "the stock allocator sizes this fabric's channels";
    }
    using namespace tt::tt_metal::distributed;
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    size_t with = 0;
    for (const auto& r : built_routers(*mesh)) {
        if (!r.layout->host_rdma_sender.has_value()) {
            EXPECT_ANY_THROW(control_plane.get_host_rdma_connection_info(r.node, r.chan)) << r.name();
            continue;
        }
        EXPECT_NE(r.layout->host_rdma_sender, r.layout->worker_sender) << r.name();
        const auto& want = r.layout->senders[0].at(*r.layout->host_rdma_sender);
        const auto info = control_plane.get_host_rdma_connection_info(r.node, r.chan);
        EXPECT_EQ(info.edm_buffer_base_addr, want.base_address) << r.name();
        EXPECT_EQ(info.num_buffers_per_channel, want.num_slots) << r.name();
        EXPECT_EQ(info.worker_free_slots_stream_id, want.credit_register) << r.name();
        ++with;
    }
    EXPECT_GT(with, 0u);
    mesh->close();
    rtoptions.set_enable_fabric_host_rdma(false);
}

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
        // with channels sized per router a link-down port's router relays and has no VC2 receiver to connect to
        if (sizes_channels_per_router() && !port.link_trained) {
            EXPECT_EQ(md.vc2_receiver_channel_slots, 0u) << port.node << " chan " << int(port.eth_chan);
            continue;
        }
        const auto& layout = control_plane.get_fabric_context().get_builder_context().get_router_channel_layout(
            port.node, port.eth_chan);
        EXPECT_NE(md.vc2_receiver_channel_addr, 0u) << port.node << " chan " << int(port.eth_chan);
        EXPECT_EQ(md.vc2_receiver_channel_slots, layout.receivers[2].at(0).num_slots);
        EXPECT_TRUE(layout.worker_sender.has_value()) << "no channel for the domain's outward writer";
    }
    std::cout << z_routers << " inter-domain routers on Z" << std::endl;
    mesh->close();
}

TEST_F(GraphFabricInterDomain, BuildsRepeat) {
    const char* planes = std::getenv("TT_FABRIC_ROUTING_PLANES");
    expect_builds_repeat([&] {
        SetFabricConfig(
            FabricConfig::FABRIC_2D,
            FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE,
            planes ? std::optional<uint8_t>(static_cast<uint8_t>(std::stoul(planes))) : std::nullopt);
    });
}

// With host RDMA on, a perimeter router has a host_rdma channel unless it relays a down link or takes a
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
            // a channel of its own beside the worker's (0): last in the stock layouts, second in per-router ones
            ASSERT_LT(*layout.host_rdma_sender, layout.senders[0].size())
                << port.node << " chan " << int(port.eth_chan);
            EXPECT_EQ(*layout.host_rdma_sender, sizes_channels_per_router() ? 1u : layout.senders[0].size() - 1)
                << port.node << " chan " << int(port.eth_chan);
            EXPECT_EQ(
                control_plane.get_host_rdma_connection_info(port.node, port.eth_chan).edm_buffer_base_addr,
                layout.senders[0][*layout.host_rdma_sender].base_address)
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

}  // namespace
}  // namespace tt::tt_fabric::graph
