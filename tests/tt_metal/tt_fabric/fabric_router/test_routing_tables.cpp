// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <filesystem>
#include <map>
#include <algorithm>
#include <cstdlib>
#include <optional>
#include <set>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <yaml-cpp/yaml.h>

#include "fabric_fixture.hpp"
#include "t3k_mesh_descriptor_chip_mappings.hpp"
#include "utils.hpp"
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/mesh_coord.hpp>
#include "impl/context/metal_context.hpp"
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/experimental/fabric/topology_mapper.hpp>
#include <tt-metalium/experimental/fabric/physical_system_descriptor.hpp>
#include "tt_metal/fabric/physical_system_discovery.hpp"
#include <tt-metalium/experimental/fabric/routing_table_generator.hpp>
#include "tt_metal/fabric/fabric_host_utils.hpp"
#include "tt_metal/fabric/axis_route_topology.hpp"
#include <tt-metalium/distributed_context.hpp>
#include <tt-logger/tt-logger.hpp>
#include <fmt/format.h>
#include <enchantum/enchantum.hpp>
#include <tt-metalium/experimental/fabric/topology_mapper_utils.hpp>
#include <internal/blitz_decode_pipeline.hpp>

namespace {

constexpr auto kFabricConfig = tt::tt_fabric::FabricConfig::FABRIC_2D;
constexpr auto kReliabilityMode = tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE;

std::unique_ptr<tt::tt_fabric::ControlPlane> make_control_plane(
    const std::filesystem::path& graph_desc,
    tt::tt_fabric::FabricReliabilityMode reliability_mode = kReliabilityMode,
    tt::tt_fabric::FabricConfig fabric_config = kFabricConfig) {
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const auto& distributed_context = tt::tt_metal::MetalContext::instance().full_world_distributed_context();
    auto control_plane = std::make_unique<tt::tt_fabric::ControlPlane>(
        cluster,
        rtoptions,
        hal,
        distributed_context,
        graph_desc.string(),
        tt::tt_fabric::fabric_router_tests::make_control_plane_config(fabric_config, reliability_mode));
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    return control_plane;
}

std::unique_ptr<tt::tt_fabric::ControlPlane> make_control_plane(
    const std::filesystem::path& graph_desc,
    const std::map<tt::tt_fabric::FabricNodeId, tt::ChipId>& logical_mesh_chip_id_to_physical_chip_id_mapping) {
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const auto& distributed_context = tt::tt_metal::MetalContext::instance().full_world_distributed_context();
    auto control_plane = std::make_unique<tt::tt_fabric::ControlPlane>(
        cluster,
        rtoptions,
        hal,
        distributed_context,
        graph_desc.string(),
        logical_mesh_chip_id_to_physical_chip_id_mapping,
        tt::tt_fabric::fabric_router_tests::make_control_plane_config(kFabricConfig, kReliabilityMode));
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    return control_plane;
}

tt::tt_fabric::MeshGraph make_mesh_graph(const std::filesystem::path& mesh_graph_desc_file) {
    const tt::Cluster& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    return tt::tt_fabric::MeshGraph(cluster, mesh_graph_desc_file.string());
}

tt::tt_fabric::MeshGraph make_mesh_graph(
    const std::filesystem::path& mesh_graph_desc_file, tt::tt_fabric::FabricConfig fabric_config) {
    const tt::Cluster& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    return tt::tt_fabric::MeshGraph(cluster, mesh_graph_desc_file.string(), fabric_config);
}

// Helper struct to keep dependencies alive for RoutingTableGenerator tests
struct RoutingTableGeneratorTestHelper {
    std::unique_ptr<tt::tt_fabric::MeshGraph> mesh_graph;
    std::unique_ptr<tt::tt_metal::PhysicalSystemDescriptor> physical_system_descriptor;
    std::unique_ptr<tt::tt_fabric::TopologyMapper> topology_mapper;
    std::unique_ptr<tt::tt_fabric::RoutingTableGenerator> routing_table_generator;

    RoutingTableGeneratorTestHelper(const std::string& mesh_graph_desc_file) {
        const tt::Cluster& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
        mesh_graph = std::make_unique<tt::tt_fabric::MeshGraph>(cluster, mesh_graph_desc_file);
        const auto& distributed_context = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
        const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
        auto psd = tt::tt_metal::run_physical_system_discovery(
            *cluster.get_cluster_desc(), distributed_context, rtoptions.get_target_device());
        physical_system_descriptor = std::make_unique<tt::tt_metal::PhysicalSystemDescriptor>(std::move(psd));

        const tt::tt_fabric::MeshId bound_mesh_id = tt::tt_fabric::MeshId{0};
        const tt::tt_fabric::MeshHostRankId bound_host_rank = tt::tt_fabric::MeshHostRankId{0};

        topology_mapper = std::make_unique<tt::tt_fabric::TopologyMapper>(
            cluster, *distributed_context, *mesh_graph, *physical_system_descriptor, bound_mesh_id, bound_host_rank);

        routing_table_generator = std::make_unique<tt::tt_fabric::RoutingTableGenerator>(*topology_mapper);
    }
};

// Helper function to create RoutingTableGenerator for tests
std::unique_ptr<RoutingTableGeneratorTestHelper> make_routing_table_generator(const std::string& mesh_graph_desc_file) {
    return std::make_unique<RoutingTableGeneratorTestHelper>(mesh_graph_desc_file);
}

std::unique_ptr<tt::tt_fabric::ControlPlane> make_control_plane_1d_ring(const std::filesystem::path& graph_desc) {
    constexpr auto kFabricConfig1D = tt::tt_fabric::FabricConfig::FABRIC_1D_RING;
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const auto& distributed_context = tt::tt_metal::MetalContext::instance().full_world_distributed_context();
    auto control_plane = std::make_unique<tt::tt_fabric::ControlPlane>(
        cluster,
        rtoptions,
        hal,
        distributed_context,
        graph_desc.string(),
        tt::tt_fabric::fabric_router_tests::make_control_plane_config(kFabricConfig1D, kReliabilityMode));
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    return control_plane;
}

std::unique_ptr<tt::tt_fabric::ControlPlane> make_control_plane_1d(const std::filesystem::path& graph_desc) {
    constexpr auto kFabricConfig1D = tt::tt_fabric::FabricConfig::FABRIC_1D;
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const auto& distributed_context = tt::tt_metal::MetalContext::instance().full_world_distributed_context();
    auto control_plane = std::make_unique<tt::tt_fabric::ControlPlane>(
        cluster,
        rtoptions,
        hal,
        distributed_context,
        graph_desc.string(),
        tt::tt_fabric::fabric_router_tests::make_control_plane_config(kFabricConfig1D, kReliabilityMode));
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    return control_plane;
}

// True if a mock descriptor was provided or live hardware is a Blackhole Galaxy; else the caller skips.
bool express_link_cluster_available() {
    if (tt::tt_metal::MetalContext::instance().rtoptions().get_mock_enabled()) {
        return true;
    }
    return tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() ==
           tt::tt_metal::ClusterType::BLACKHOLE_GALAXY;
}

// A ControlPlane can only be built when the running world matches the descriptor's declared host
// ranks: fewer ranks cannot clear the single-host check, and one host's chips cannot back a mesh
// spanning several.
int world_size() {
    return static_cast<int>(*tt::tt_metal::MetalContext::instance().full_world_distributed_context().size());
}

constexpr auto kNoClusterSkipMsg =
    "not a Blackhole Galaxy: set TT_METAL_MOCK_CLUSTER_DESC_PATH to a Blackhole Galaxy descriptor from the "
    "tt-cluster-descriptors submodule (e.g. "
    "tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC20_32x4_revC_subtorus_aisleC/"
    "SC20_32x4_revC_subtorus_aisleC_cluster_desc/SC20_32x4_revC_subtorus_aisleC_cluster_desc_bh-glx-110-c07u08.yaml), "
    "or run on Blackhole Galaxy hardware.";

}  // namespace

namespace tt::tt_fabric::fabric_router_tests {

using ::testing::ElementsAre;

TEST(MeshGraphValidation, TestMGDConnections) {
    // TODO: This test is currently not implemented completely connection types currently cannot be mixed
    // Skip for now
    log_warning(tt::LogTest, "Skipping TestMGDConnections because connection types currently cannot be mixed");
    GTEST_SKIP();

    const std::filesystem::path test_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/mgd_test_connections.textproto";
    auto mesh_graph = make_mesh_graph(test_desc_path);

    auto connections = mesh_graph.get_requested_intermesh_connections();
    EXPECT_EQ(connections[0][1], 5); // 2 (relaxed) + 3 (mixed, treated as relaxed)

    auto ports = mesh_graph.get_requested_intermesh_ports();
    EXPECT_EQ(ports[0][1].size(), 1); // 1 strict connection
    auto [src_dev, dst_dev, count] = ports[0][1][0];
    EXPECT_EQ(src_dev, 0);
    EXPECT_EQ(dst_dev, 1);
    EXPECT_EQ(count, 1);

    // Bidirectional check
    EXPECT_EQ(connections[1][0], 5);
    EXPECT_EQ(ports[1][0].size(), 1);
    auto [rev_src_dev, rev_dst_dev, rev_count] = ports[1][0][0];
    EXPECT_EQ(rev_src_dev, 1);
    EXPECT_EQ(rev_dst_dev, 0);
    EXPECT_EQ(rev_count, 1);
}

TEST_F(ControlPlaneFixture, TestControlPlaneInitNoMGD) {
    // Reset MetalContext's control plane to ensure a clean state
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();

    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    // initialize_fabric_config() calls get_control_plane() which creates the control plane and writes the mapping file
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    EXPECT_NE(control_plane.get_mesh_graph().get_mesh_ids().size(), 0u);
}

// Every requested inter-mesh connection resolves at least one link: on cabled mocks a zero-link resolution
// means a dropped connection (#56762). Checked inside TestGalaxyLayoutCheck, since a separate test is another init.
void expect_every_requested_intermesh_connection_resolved(const ControlPlane& control_plane) {
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto expect_at_least_one_connection = [&](uint32_t src_mesh, uint32_t dst_mesh, uint32_t requested) {
        const auto pairs = control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(
            MeshId{src_mesh}, MeshId{dst_mesh});
        EXPECT_FALSE(pairs.empty()) << fmt::format(
            "MGD requests an inter-mesh connection ({} channel(s)) between mesh {} and mesh {}, but ZERO "
            "connections resolved after control plane init",
            requested,
            src_mesh,
            dst_mesh);
    };
    // Mesh-level (RELAXED-style) requested connections.
    for (const auto& [src_mesh, dst_map] : mesh_graph.get_requested_intermesh_connections()) {
        for (const auto& [dst_mesh, requested_channels] : dst_map) {
            expect_at_least_one_connection(src_mesh, dst_mesh, requested_channels);
        }
    }
    // Device-level (STRICT-style) requested ports.
    for (const auto& [src_mesh, dst_map] : mesh_graph.get_requested_intermesh_ports()) {
        for (const auto& [dst_mesh, port_list] : dst_map) {
            expect_at_least_one_connection(src_mesh, dst_mesh, static_cast<uint32_t>(port_list.size()));
        }
    }
}

// Galaxy layout validation: MGD host topology vs runtime, plus per-host rank-group tray/asic checks.
// Two-tray 4x4 rank groups and four-tray split-host 4x4 layouts are both handled here; split-host is
// selected when the mesh spans multiple hosts or uses trays {1,2,3,4}.
TEST_F(ControlPlaneFixture, TestGalaxyLayoutCheck) {
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_config_for_active_mgd(), tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    expect_mesh_graph_host_topology_matches_runtime(control_plane);
    expect_galaxy_rank_group_checks(control_plane);
    expect_every_requested_intermesh_connection_resolved(control_plane);
}

// Zero-link tolerance (#56762) on two quads with no links between them (disconnected_sc36_quads_mapping.yaml):
// init succeeds and the RELAXED connection resolves zero both ways.
TEST_F(ControlPlaneFixture, TestDisconnectedQuadsZeroIntermeshResolved) {
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_config_for_active_mgd(), tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();

    EXPECT_EQ(mesh_graph.get_mesh_ids().size(), 2u);

    const auto& requested = mesh_graph.get_requested_intermesh_connections();
    ASSERT_TRUE(requested.contains(0) && requested.at(0).contains(1))
        << "Fixture error: the MGD must declare a mesh 0 <-> mesh 1 RELAXED connection";

    // Requested, but zero physical connections resolve in either direction.
    EXPECT_TRUE(control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(MeshId{0}, MeshId{1}).empty())
        << "The quads come from different captures with no shared links; nothing may resolve 0 -> 1";
    EXPECT_TRUE(control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(MeshId{1}, MeshId{0}).empty())
        << "The quads come from different captures with no shared links; nothing may resolve 1 -> 0";
}

// Each mesh in the llama line MGD resolves to its own declared config: 4x8 RING,LINE -> FABRIC_2D_TORUS_Y,
// 4x2 LINE,LINE -> FABRIC_2D.
TEST_F(ControlPlaneFixture, TestLlamaLinePerMeshFabricConfig) {
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_config_for_active_mgd(), tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    expect_mesh_graph_host_topology_matches_runtime(control_plane);

    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto mesh_ids = mesh_graph.get_mesh_ids();
    EXPECT_EQ(mesh_ids.size(), 4u);
    for (const auto mesh_id : mesh_ids) {
        // 4x8 meshes have 32 chips and default to TORUS_Y; 4x2 meshes have 8 chips and default to FABRIC_2D.
        const auto num_chips = mesh_graph.get_chip_ids(mesh_id).size();
        const auto expected =
            num_chips == 32 ? tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y : tt::tt_fabric::FabricConfig::FABRIC_2D;
        EXPECT_EQ(mesh_graph.get_mesh_graph_descriptor().default_fabric_config_from_dim_types(mesh_id), expected)
            << "mesh " << *mesh_id << " (" << num_chips << " chips)";
    }
}

// A different concrete config per mesh must still build a control plane consistent on every rank. Mesh 1 keeps
// FABRIC_2D_TORUS_Y, every other mesh -> FABRIC_2D, so the two 32-chip meshes (0 and 1) run different configs and
// mesh 0 deviates from its dim_types default. init_control_plane gathers these configs before building the
// MeshGraph; without that gather a rank would apply its own mesh's config to every mesh and throw.
TEST_F(ControlPlaneFixture, TestPerMeshHeterogeneousConfigDiffersPerRank) {
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    // Set this rank's own mesh inline: mesh 1 stays FABRIC_2D_TORUS_Y, every other mesh -> FABRIC_2D.
    const auto owned_mesh_id = tt::tt_metal::MetalContext::instance().rtoptions().get_fabric_mesh_id();
    const auto rank_fabric_config =
        (*owned_mesh_id == 1) ? tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y : tt::tt_fabric::FabricConfig::FABRIC_2D;
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        rank_fabric_config, tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    // Building the control plane without a cross-rank throw is the regression. Also confirm every rank agrees on
    // the mesh set and that this rank resolved to the config assigned to its own mesh.
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    expect_mesh_graph_host_topology_matches_runtime(control_plane);

    const auto& mesh_graph = control_plane.get_mesh_graph();
    EXPECT_EQ(mesh_graph.get_mesh_ids().size(), 4u);
    EXPECT_EQ(control_plane.get_fabric_config(), rank_fabric_config) << "owned mesh " << *owned_mesh_id;
}

// MGD_DEFAULT ("FROM MGD"): each mesh takes its own dim_types config, resolved identically on every rank (4x8 ->
// FABRIC_2D_TORUS_Y, 4x2 -> FABRIC_2D). Companion to TestPerMeshHeterogeneousConfigDiffersPerRank.
TEST_F(ControlPlaneFixture, TestPerMeshHeterogeneousConfigFromMgd) {
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::MGD_DEFAULT,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    expect_mesh_graph_host_topology_matches_runtime(control_plane);

    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto mesh_ids = mesh_graph.get_mesh_ids();
    EXPECT_EQ(mesh_ids.size(), 4u);
    for (const auto mesh_id : mesh_ids) {
        const auto num_chips = mesh_graph.get_chip_ids(mesh_id).size();
        const auto expected =
            num_chips == 32 ? tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y : tt::tt_fabric::FabricConfig::FABRIC_2D;
        EXPECT_EQ(mesh_graph.get_mesh_graph_descriptor().default_fabric_config_from_dim_types(mesh_id), expected)
            << "mesh " << *mesh_id << " (" << num_chips << " chips)";
    }
}

// Negative: the gather must reject a split where ranks of the SAME mesh ask for different configs. Here mesh 0's
// host_rank 0 asks for FABRIC_2D_TORUS_Y while its other ranks ask for FABRIC_2D;
// validate_fabric_config_compatibility() fatals identically on every rank ("FabricConfig must match...").
TEST_F(ControlPlaneFixture, TestPerMeshHeterogeneousConfigRejectsDivergentConfigWithinMesh) {
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto mesh_id = rtoptions.get_fabric_mesh_id();
    const auto host_rank = rtoptions.get_fabric_mesh_host_rank();
    // Break mesh 0's agreement: host_rank 0 asks for TORUS_Y, every other rank asks for FABRIC_2D.
    const auto bad_config = (*mesh_id == 0 && *host_rank == 0) ? tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y
                                                               : tt::tt_fabric::FabricConfig::FABRIC_2D;
    // set_fabric_config() may itself rebuild the control plane and throw there, so wrap it and
    // initialize_fabric_config() together.
    EXPECT_ANY_THROW({
        tt::tt_metal::MetalContext::instance().set_fabric_config(
            bad_config, tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
        tt::tt_metal::MetalContext::instance().initialize_fabric_config();
    });
}

// Negative: every FabricConfigDescriptor field other than fabric_config, mesh_id and host_rank must be identical on
// every rank. Here all ranks agree on fabric_config (FABRIC_2D) but one rank uses a different reliability_mode, and
// validate_fabric_config_compatibility() must reject it. reliability_mode stands in for all such uniform fields.
TEST_F(ControlPlaneFixture, TestPerMeshHeterogeneousConfigRejectsDivergentReliabilityMode) {
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto mesh_id = rtoptions.get_fabric_mesh_id();
    const auto host_rank = rtoptions.get_fabric_mesh_host_rank();
    // One rank uses STRICT reliability while every other rank uses RELAXED, with the per-mesh fabric_config kept
    // uniform (FABRIC_2D) so only the non-fabric_config field diverges.
    const auto reliability = (*mesh_id == 0 && *host_rank == 0)
                                 ? tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE
                                 : tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE;
    // set_fabric_config() rebuilds the control plane (and thus runs the cross-rank validation), so the fatal can
    // fire there rather than in initialize_fabric_config(); wrap both.
    EXPECT_ANY_THROW({
        tt::tt_metal::MetalContext::instance().set_fabric_config(tt::tt_fabric::FabricConfig::FABRIC_2D, reliability);
        tt::tt_metal::MetalContext::instance().initialize_fabric_config();
    });
}

// Galaxy corner folding: mesh endpoints (first/last logical chips) must map to tray-corner ASICs.
TEST_F(ControlPlaneFixture, TestGalaxyCornerPins) {
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_config_for_active_mgd(), tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    expect_mesh_graph_host_topology_matches_runtime(control_plane);
    expect_galaxy_corner_folding_check(control_plane);
}

TEST(MeshGraphValidation, TestT3kMeshGraphInit) {
    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/t3k_mesh_graph_descriptor.textproto";
    auto mesh_graph_desc = make_mesh_graph(t3k_mesh_graph_desc_path);
    EXPECT_EQ(
        mesh_graph_desc.get_coord_range(MeshId{0}, MeshHostRankId(0)),
        MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 3)));
}

TEST(MeshGraphValidation, TestT3kCollapsedTorusYRetainsMeshDirections) {
    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/t3k_mesh_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(t3k_mesh_graph_desc_path, tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y);
    const auto& connectivity = mesh_graph.get_intra_mesh_connectivity().at(0);

    // In a two-row mesh, the torus wrap neighbor is the same chip as the ordinary vertical neighbor. It must retain
    // normal mesh directionality rather than collapsing both ends of the link onto NORTH.
    EXPECT_EQ(connectivity.at(0).at(4).port_direction, RoutingDirection::S);
    EXPECT_EQ(connectivity.at(4).at(0).port_direction, RoutingDirection::N);

    // The torus on axis 0 comes from the fabric config (the T3K MGD declares LINE), so the N/S edge
    // ports are reserved for the torus and excluded from inter-mesh use even though the collapsed
    // axis realizes no wrap cable (issue #54650). The non-torus axis keeps its boundary ports.
    const auto& edge_ports = mesh_graph.get_mesh_edge_ports_to_chip_id().at(0);
    EXPECT_EQ(edge_ports.count({RoutingDirection::N, 0}), 0u);
    EXPECT_EQ(edge_ports.count({RoutingDirection::S, 0}), 0u);
    EXPECT_EQ(edge_ports.at({RoutingDirection::W, 0}), 0);
}

// The MGD's dim_types default builds the same graph as no override, and differs from an explicit FABRIC_2D, which
// restricts the galaxy's declared E/W torus to a mesh and frees its edge ports.
TEST(MeshGraphValidation, TestMgdDefaultMatchesDimTypes) {
    const std::filesystem::path torus_x_mgd_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_torus_x_graph_descriptor.textproto";
    const auto default_config = tt::tt_fabric::MeshGraphDescriptor(torus_x_mgd_path, /*backwards_compatible=*/true)
                                    .default_fabric_config_from_dim_types(MeshId{0});
    EXPECT_EQ(default_config, tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_X);

    auto from_dim_types = make_mesh_graph(torus_x_mgd_path);
    auto mgd_default = make_mesh_graph(torus_x_mgd_path, default_config);
    auto mesh_2d = make_mesh_graph(torus_x_mgd_path, tt::tt_fabric::FabricConfig::FABRIC_2D);

    EXPECT_EQ(
        mgd_default.get_mesh_edge_ports_to_chip_id().at(0), from_dim_types.get_mesh_edge_ports_to_chip_id().at(0));
    EXPECT_NE(mgd_default.get_mesh_edge_ports_to_chip_id().at(0), mesh_2d.get_mesh_edge_ports_to_chip_id().at(0));

    const auto& expected = from_dim_types.get_intra_mesh_connectivity().at(0);
    const auto& actual = mgd_default.get_intra_mesh_connectivity().at(0);
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t chip = 0; chip < expected.size(); ++chip) {
        ASSERT_EQ(actual[chip].size(), expected[chip].size()) << "chip " << chip;
        for (const auto& [neighbor, edge] : expected[chip]) {
            ASSERT_TRUE(actual[chip].contains(neighbor)) << "chip " << chip << " neighbor " << neighbor;
            EXPECT_EQ(actual[chip].at(neighbor).port_direction, edge.port_direction);
        }
    }
}

// Torus edge-port reservation is decided per axis by who declared the torus (issue #54650), pinned
// on the mixed-origin case: the 4-stage 2x2 pipeline-ring MGD declares dim_types [RING, LINE], and
// FABRIC_2D_TORUS_XY is requested on top. Axis 0's torus is MGD-declared, so it keeps its boundary
// ports; axis 1's torus exists only in the fabric config, so its ports are reserved.
TEST(MeshGraphValidation, Test2x2StageRingPortReservationByTorusOrigin) {
    const std::filesystem::path mgd_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/"
        "fabric_cpu_only_single_galaxy_2x2_ring_4stage_ring_mesh_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(mgd_path, tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY);
    for (const auto& mesh_id : mesh_graph.get_mesh_ids()) {
        const auto& edge_ports = mesh_graph.get_mesh_edge_ports_to_chip_id().at(*mesh_id);
        EXPECT_EQ(edge_ports.at({RoutingDirection::N, 0}), 0);
        EXPECT_EQ(edge_ports.at({RoutingDirection::S, 0}), 2);
        EXPECT_EQ(edge_ports.count({RoutingDirection::E, 0}), 0u);
        EXPECT_EQ(edge_ports.count({RoutingDirection::W, 0}), 0u);
    }
}

TEST_F(ControlPlaneFixture, TestT3kControlPlaneInit) {
    // Reset MetalContext's control plane to ensure it doesn't interfere with the test's custom control plane
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();

    // Delete any existing mapping file to ensure we check the one written by the test's ControlPlane
    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& distributed_context = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
    int world_size = *distributed_context->size();
    int rank = *distributed_context->rank();
    std::filesystem::path generated_dir = std::filesystem::path(rtoptions.get_logs_dir()) / "generated" / "fabric";
    std::string generated_filename =
        "asic_to_fabric_node_mapping_rank_" + std::to_string(rank + 1) + "_of_" + std::to_string(world_size) + ".yaml";
    std::filesystem::path generated_file = generated_dir / generated_filename;
    if (std::filesystem::exists(generated_file)) {
        std::filesystem::remove(generated_file);
    }

    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/t3k_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(t3k_mesh_graph_desc_path);

    check_asic_mapping_against_golden("TestT3kControlPlaneInit", "ControlPlaneFixture_T3k");
}

TEST_F(ControlPlaneFixture, TestT3kFabricRoutes) {
    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/t3k_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(t3k_mesh_graph_desc_path);

    auto valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 0);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 7), chan);
        EXPECT_EQ(!path.empty(), true);
    }
    valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 1);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 7), chan);
        EXPECT_EQ(!path.empty(), true);
    }
}

TEST_F(ControlPlaneFixture, TestT3k1x8FabricRoutes) {
    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_1x8_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane_1d_ring(t3k_mesh_graph_desc_path);

    auto valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 0);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 7), chan);
        EXPECT_EQ(!path.empty(), true);
    }
    valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 1);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 7), chan);
        EXPECT_EQ(!path.empty(), true);
    }

    // Test that all forwarding directions are valid
    auto src_fabric_node_id = FabricNodeId(MeshId{0}, 0);
    for (unsigned int x = 1; x < 8; ++x) {
        auto dst_fabric_node_id = FabricNodeId(MeshId{0}, x);
        auto forwarding_direction = control_plane->get_forwarding_direction(src_fabric_node_id, dst_fabric_node_id);
        EXPECT_EQ(forwarding_direction.has_value(), true);
    }
}

TEST_F(ControlPlaneFixture, TestSingleGalaxy1x32ControlPlaneInit) {
    const std::filesystem::path galaxy_6u_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/galaxy_1x32_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane_1d(galaxy_6u_mesh_graph_desc_path);

    check_asic_mapping_against_golden("TestSingleGalaxy1x32ControlPlaneInit", "ControlPlaneFixture_SingleGalaxy_1x32");
}

TEST_F(ControlPlaneFixture, TestSingleGalaxy1x32FabricRoutes) {
    const std::filesystem::path galaxy_6u_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/galaxy_1x32_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane_1d(galaxy_6u_mesh_graph_desc_path);

    // Test routing from first chip (0) to last chip (31) in the 1x32 topology
    auto valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 0);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 31), chan);
        EXPECT_EQ(!path.empty(), true);
    }

    // Test routing on second routing plane
    valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 1);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 31), chan);
        EXPECT_EQ(!path.empty(), true);
    }

    // Test that all forwarding directions are valid
    auto src_fabric_node_id = FabricNodeId(MeshId{0}, 0);
    for (unsigned int x = 1; x < 32; ++x) {
        auto dst_fabric_node_id = FabricNodeId(MeshId{0}, x);
        auto forwarding_direction = control_plane->get_forwarding_direction(src_fabric_node_id, dst_fabric_node_id);
        EXPECT_EQ(forwarding_direction.has_value(), true);
    }
}

TEST_F(ControlPlaneFixture, TestSingleGalaxy1x16ControlPlaneInit) {
    GTEST_SKIP();
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_1D_RING,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    const std::filesystem::path galaxy_6u_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/single_galaxy_1x16_torus_graph_descriptor.textproto";
    auto control_plane = make_control_plane_1d(galaxy_6u_mesh_graph_desc_path);
}

TEST_F(ControlPlaneFixture, TestSingleGalaxy1x16FabricRoutes) {
    GTEST_SKIP();
    const std::filesystem::path galaxy_6u_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/single_galaxy_1x16_torus_graph_descriptor.textproto";
    auto control_plane = make_control_plane_1d(galaxy_6u_mesh_graph_desc_path);

    // Test routing from first chip (0) to last chip (15) in the 1x16 topology
    auto valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 0);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 15), chan);
        EXPECT_EQ(!path.empty(), true);
    }

    // Test routing on second routing plane
    valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 1);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 15), chan);
        EXPECT_EQ(!path.empty(), true);
    }

    // Test that all forwarding directions are valid
    auto src_fabric_node_id = FabricNodeId(MeshId{0}, 0);
    for (unsigned int x = 1; x < 16; ++x) {
        auto dst_fabric_node_id = FabricNodeId(MeshId{0}, x);
        auto forwarding_direction = control_plane->get_forwarding_direction(src_fabric_node_id, dst_fabric_node_id);
        EXPECT_EQ(forwarding_direction.has_value(), true);
    }
}

class T3kCustomMeshGraphControlPlaneFixture
    : public ControlPlaneFixture,
      public testing::WithParamInterface<std::tuple<std::string, std::vector<std::vector<EthCoord>>>> {};

TEST_P(T3kCustomMeshGraphControlPlaneFixture, TestT3kMeshGraphInit) {
    auto [mesh_graph_desc_path, _] = GetParam();
    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) / mesh_graph_desc_path;
    auto mesh_graph_desc = make_mesh_graph(t3k_mesh_graph_desc_path);
}

TEST_P(T3kCustomMeshGraphControlPlaneFixture, TestT3kControlPlaneInit) {
    auto [mesh_graph_desc_path, mesh_graph_eth_coords] = GetParam();

    // Reset MetalContext's control plane to ensure it doesn't interfere with the test's custom control plane
    // This prevents MetalContext from creating an auto-discovery control plane that writes a mapping file first
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();

    // Delete any existing mapping file to ensure we check the one written by the test's ControlPlane
    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& distributed_context = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
    int world_size = *distributed_context->size();
    int rank = *distributed_context->rank();
    std::filesystem::path generated_dir = std::filesystem::path(rtoptions.get_logs_dir()) / "generated" / "fabric";
    std::string generated_filename =
        "asic_to_fabric_node_mapping_rank_" + std::to_string(rank + 1) + "_of_" + std::to_string(world_size) + ".yaml";
    std::filesystem::path generated_file = generated_dir / generated_filename;
    if (std::filesystem::exists(generated_file)) {
        std::filesystem::remove(generated_file);
    }

    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) / mesh_graph_desc_path;
    auto control_plane = make_control_plane(
        t3k_mesh_graph_desc_path.string(), get_physical_chip_mapping_from_eth_coords_mapping(mesh_graph_eth_coords));

    // Extract MGD filename (without extension) for golden file naming
    std::filesystem::path mgd_path(mesh_graph_desc_path);
    std::string mgd_filename = mgd_path.stem().string();
    // Replace any special characters that might cause issues in filenames
    std::replace(mgd_filename.begin(), mgd_filename.end(), '/', '_');
    std::replace(mgd_filename.begin(), mgd_filename.end(), '-', '_');

    // Extract parameter index from test name (format: TestName/Index)
    const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string full_test_name = std::string(test_info->test_suite_name()) + "/" + test_info->name();
    int param_index = 0;
    // Test name format: TestSuiteName/TestName/Index
    size_t last_slash = full_test_name.find_last_of('/');
    if (last_slash != std::string::npos && last_slash + 1 < full_test_name.length()) {
        try {
            param_index = std::stoi(full_test_name.substr(last_slash + 1));
        } catch (...) {
            // If parsing fails, try to find index by searching through parameters
            for (size_t i = 0; i < t3k_mesh_descriptor_chip_mappings.size(); ++i) {
                if (std::get<0>(t3k_mesh_descriptor_chip_mappings[i]) == mesh_graph_desc_path &&
                    std::get<1>(t3k_mesh_descriptor_chip_mappings[i]) == mesh_graph_eth_coords) {
                    param_index = i;
                    break;
                }
            }
        }
    }

    std::string golden_name =
        "T3kCustomMeshGraph_TestT3kControlPlaneInit_" + mgd_filename + "_" + std::to_string(param_index);

    check_asic_mapping_against_golden("TestT3kControlPlaneInit", golden_name);
}

TEST_P(T3kCustomMeshGraphControlPlaneFixture, TestT3kFabricRoutes) {
    std::srand(std::time(nullptr));  // Seed the RNG
    auto [mesh_graph_desc_path, mesh_graph_eth_coords] = GetParam();
    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) / mesh_graph_desc_path;
    auto control_plane = make_control_plane(
        t3k_mesh_graph_desc_path.string(), get_physical_chip_mapping_from_eth_coords_mapping(mesh_graph_eth_coords));

    for (const auto& src_mesh : control_plane->get_user_physical_mesh_ids()) {
        for (const auto& dst_mesh : control_plane->get_user_physical_mesh_ids()) {
            auto src_mesh_shape = control_plane->get_physical_mesh_shape(src_mesh);
            auto src_mesh_size = src_mesh_shape.mesh_size();
            auto dst_mesh_shape = control_plane->get_physical_mesh_shape(dst_mesh);
            auto dst_mesh_size = dst_mesh_shape.mesh_size();
            auto src_fabric_node_id = FabricNodeId(src_mesh, std::rand() % src_mesh_size);
            auto active_fabric_eth_channels = control_plane->get_active_fabric_eth_channels(src_fabric_node_id);
            EXPECT_GT(active_fabric_eth_channels.size(), 0);
            for (auto [chan, direction] : active_fabric_eth_channels) {
                auto dst_fabric_node_id = FabricNodeId(dst_mesh, std::rand() % dst_mesh_size);
                auto path = control_plane->get_fabric_route(src_fabric_node_id, dst_fabric_node_id, chan);
                EXPECT_EQ(src_fabric_node_id == dst_fabric_node_id ? path.empty() : !path.empty(), true);
            }
        }
    }
}

TEST_F(ControlPlaneFixture, TestT3kDisjointFabricRoutes) {
    auto [mesh_graph_desc_path, mesh_graph_eth_coords] = t3k_disjoint_mesh_descriptor_chip_mappings[0];
    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) / mesh_graph_desc_path;
    auto control_plane = make_control_plane(
        t3k_mesh_graph_desc_path.string(), get_physical_chip_mapping_from_eth_coords_mapping(mesh_graph_eth_coords));

    auto valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 0);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 3), chan);
        EXPECT_EQ(!path.empty(), true);
    }
    valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{1}, 0), 0);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{1}, 0), FabricNodeId(MeshId{1}, 3), chan);
        EXPECT_EQ(!path.empty(), true);
    }
    valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 0);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{1}, 3), chan);
        EXPECT_EQ(path.empty(), true);
        auto direction = control_plane->get_forwarding_direction(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{1}, 3));
        EXPECT_EQ(direction.has_value(), false);
    }
}

INSTANTIATE_TEST_SUITE_P(
    T3kCustomMeshGraphControlPlaneTests,
    T3kCustomMeshGraphControlPlaneFixture,
    ::testing::ValuesIn(t3k_mesh_descriptor_chip_mappings));

// A ControlPlane built with MGD_DEFAULT reports the owned mesh's dim_types default, not MGD_DEFAULT.
TEST_F(ControlPlaneFixture, TestMgdDefaultResolvesToDimTypes) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::GALAXY) {
        GTEST_SKIP() << "Needs a (mock) WH galaxy";
    }
    const std::filesystem::path mgd_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_mesh_graph_descriptor.textproto";
    auto control_plane = std::make_unique<tt::tt_fabric::ControlPlane>(
        tt::tt_metal::MetalContext::instance().get_cluster(),
        tt::tt_metal::MetalContext::instance().rtoptions(),
        tt::tt_metal::MetalContext::instance().hal(),
        tt::tt_metal::MetalContext::instance().full_world_distributed_context(),
        mgd_path.string(),
        tt::tt_fabric::fabric_router_tests::make_control_plane_config(
            tt::tt_fabric::FabricConfig::MGD_DEFAULT, kReliabilityMode));
    EXPECT_EQ(
        control_plane->get_fabric_config(),
        control_plane->get_mesh_graph().get_mesh_graph_descriptor().default_fabric_config_from_dim_types(MeshId{0}));
    EXPECT_NE(control_plane->get_fabric_config(), tt::tt_fabric::FabricConfig::MGD_DEFAULT);
    EXPECT_EQ(control_plane->get_mesh_graph().get_mesh_graph_descriptor_path(), mgd_path);
}

TEST_F(ControlPlaneFixture, TestSingleGalaxyControlPlaneInit) {
    const std::filesystem::path single_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(single_galaxy_mesh_graph_desc_path.string());

    expect_galaxy_corner_folding_check(*control_plane);

    // Create physical system descriptor to access ASIC information
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const auto& distributed_context = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    auto psd = tt::tt_metal::run_physical_system_discovery(
        *cluster.get_cluster_desc(), distributed_context, rtoptions.get_target_device());
    auto physical_system_descriptor = std::make_unique<tt::tt_metal::PhysicalSystemDescriptor>(std::move(psd));

    // Test that fabric node id 0 maps to a valid ASIC location and tray id
    FabricNodeId fabric_node_id_0(MeshId{0}, 0);
    auto physical_chip_id_0 = control_plane->get_physical_chip_id_from_fabric_node_id(fabric_node_id_0);
    const auto& chip_unique_ids = cluster.get_unique_chip_ids();
    uint64_t asic_id_0 = 0;
    auto it0 = std::find_if(
        chip_unique_ids.begin(), chip_unique_ids.end(), [&](const auto& p) { return p.first == physical_chip_id_0; });
    if (it0 != chip_unique_ids.end()) {
        asic_id_0 = it0->second;
    }
    EXPECT_GT(asic_id_0, 0) << "ASIC ID should be greater than 0 for fabric node id 0";
    auto tray_id_0 = physical_system_descriptor->get_tray_id(tt::tt_metal::AsicID{asic_id_0});
    auto asic_location_0 = physical_system_descriptor->get_asic_location(tt::tt_metal::AsicID{asic_id_0});
    EXPECT_GT(*tray_id_0, 0) << "Tray ID should be greater than 0 for fabric node id 0";
    EXPECT_GE(*asic_location_0, 0) << "ASIC location should be non-negative for fabric node id 0";

    // Test that fabric node id 1 maps to tray 1, ASIC location 5 (per pinnings)
    FabricNodeId fabric_node_id_1(MeshId{0}, 1);
    auto physical_chip_id_1 = control_plane->get_physical_chip_id_from_fabric_node_id(fabric_node_id_1);
    uint64_t asic_id_1 = 0;
    auto it1 = std::find_if(
        chip_unique_ids.begin(), chip_unique_ids.end(), [&](const auto& p) { return p.first == physical_chip_id_1; });
    if (it1 != chip_unique_ids.end()) {
        asic_id_1 = it1->second;
    }
    EXPECT_GT(asic_id_1, 0) << "ASIC ID should be greater than 0 for fabric node id 1";
    auto tray_id_1 = physical_system_descriptor->get_tray_id(tt::tt_metal::AsicID{asic_id_1});
    auto asic_location_1 = physical_system_descriptor->get_asic_location(tt::tt_metal::AsicID{asic_id_1});
    EXPECT_EQ(*tray_id_1, 1) << "Fabric node id 1 should map to tray ID 1";
    EXPECT_EQ(*asic_location_1, 5) << "Fabric node id 1 should map to ASIC location 5";

    // Test that fabric node id y_size (4) maps to tray 1, ASIC location 2 (per pinnings)
    int y_size = control_plane->get_physical_mesh_shape(MeshId{0})[1];
    FabricNodeId fabric_node_id_y_size(MeshId{0}, y_size);
    auto physical_chip_id_y_size = control_plane->get_physical_chip_id_from_fabric_node_id(fabric_node_id_y_size);
    uint64_t asic_id_y_size = 0;
    auto it_ys = std::find_if(chip_unique_ids.begin(), chip_unique_ids.end(), [&](const auto& p) {
        return p.first == physical_chip_id_y_size;
    });
    if (it_ys != chip_unique_ids.end()) {
        asic_id_y_size = it_ys->second;
    }
    EXPECT_GT(asic_id_y_size, 0) << "ASIC ID should be greater than 0 for fabric node id " << y_size;
    auto tray_id_y_size = physical_system_descriptor->get_tray_id(tt::tt_metal::AsicID{asic_id_y_size});
    auto asic_location_y_size = physical_system_descriptor->get_asic_location(tt::tt_metal::AsicID{asic_id_y_size});
    EXPECT_EQ(*tray_id_y_size, 1) << "Fabric node id " << y_size << " should map to tray ID 1";
    EXPECT_EQ(*asic_location_y_size, 2) << "Fabric node id " << y_size << " should map to ASIC location 2";

    check_asic_mapping_against_golden("TestSingleGalaxyControlPlaneInit", "ControlPlaneFixture_SingleGalaxy");
}

// Checks that auto-discovery still reports all 32 chips on a galaxy that only wraps on Y.
TEST_F(ControlPlaneFixture, ProbeWormholeSingleGalaxyAutoDiscoveryFullCoverage) {
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const auto& dctx = tt::tt_metal::MetalContext::instance().full_world_distributed_context();

    // Auto-discovery must map every physical chip, whatever fabric type it settles on.
    const std::size_t expected_chips = cluster.number_of_devices();

    auto check_full_coverage = [&](const std::string& label, tt::tt_fabric::FabricConfig cfg) {
        SCOPED_TRACE(label);
        std::unique_ptr<tt::tt_fabric::ControlPlane> cp;
        ASSERT_NO_THROW(
            cp = std::make_unique<tt::tt_fabric::ControlPlane>(
                cluster,
                rtoptions,
                hal,
                dctx,
                tt::tt_fabric::fabric_router_tests::make_control_plane_config(cfg, kReliabilityMode)));

        const auto mesh_ids = cp->get_user_physical_mesh_ids();
        ASSERT_EQ(mesh_ids.size(), 1u) << "Auto-discovery should produce a single mesh on a single galaxy";

        const auto mesh_shape = cp->get_physical_mesh_shape(mesh_ids.front());
        EXPECT_EQ(mesh_shape.mesh_size(), expected_chips)
            << "Auto-discovery dropped chips: got " << mesh_shape.mesh_size() << " of " << expected_chips;
        EXPECT_TRUE(
            mesh_shape == tt::tt_metal::distributed::MeshShape(8, 4) ||
            mesh_shape == tt::tt_metal::distributed::MeshShape(4, 8))
            << "Expected an 8x4 (or 4x8) mesh, got: " << mesh_shape[0] << "x" << mesh_shape[1];
    };

    check_full_coverage("FABRIC_1D_RING", tt::tt_fabric::FabricConfig::FABRIC_1D_RING);
    check_full_coverage("FABRIC_2D", tt::tt_fabric::FabricConfig::FABRIC_2D);
}

TEST_F(ControlPlaneFixture, TestSingleGalaxyMeshAPIs) {
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    auto user_meshes = control_plane.get_user_physical_mesh_ids();
    EXPECT_EQ(user_meshes.size(), 1);
    EXPECT_EQ(user_meshes[0], MeshId{0});
    auto mesh_shape = control_plane.get_physical_mesh_shape(MeshId{0});
    EXPECT_TRUE(
        mesh_shape == tt::tt_metal::distributed::MeshShape(8, 4) ||
        mesh_shape == tt::tt_metal::distributed::MeshShape(4, 8))
        << "Expected mesh shape to be either 8x4 or 4x8, got: (" << mesh_shape[0] << "x" << mesh_shape[1] << ")";
}

TEST(MeshGraphValidation, TestT3kDualHostMeshGraph) {
    const std::filesystem::path t3k_dual_host_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_dual_host_mesh_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(t3k_dual_host_mesh_graph_desc_path);

    EXPECT_THAT(mesh_graph.get_mesh_ids(), ElementsAre(MeshId{0}));

    // Check host ranks by accessing the values vector
    const auto& host_ranks = mesh_graph.get_host_ranks(MeshId{0});
    EXPECT_EQ(host_ranks, MeshContainer<MeshHostRankId>(MeshShape(1, 2), {MeshHostRankId(0), MeshHostRankId(1)}));

    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{0}), MeshShape(2, 4));
    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{0}, MeshHostRankId(0)), MeshShape(2, 2));
    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{0}, MeshHostRankId(1)), MeshShape(2, 2));

    EXPECT_EQ(mesh_graph.get_coord_range(MeshId{0}), MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 3)));
    EXPECT_EQ(
        mesh_graph.get_coord_range(MeshId{0}, MeshHostRankId(0)),
        MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 1)));
    EXPECT_EQ(
        mesh_graph.get_coord_range(MeshId{0}, MeshHostRankId(1)),
        MeshCoordinateRange(MeshCoordinate(0, 2), MeshCoordinate(1, 3)));

    EXPECT_THAT(mesh_graph.get_mesh_ids(), ElementsAre(MeshId{0}));

    EXPECT_EQ(
        mesh_graph.get_chip_ids(MeshId{0}),
        MeshContainer<ChipId>(MeshShape(2, 4), std::vector<ChipId>{0, 1, 2, 3, 4, 5, 6, 7}));
    EXPECT_EQ(
        mesh_graph.get_chip_ids(MeshId{0}, MeshHostRankId(0)),
        MeshContainer<ChipId>(MeshShape(2, 2), std::vector<ChipId>{0, 1, 4, 5}));
    EXPECT_EQ(
        mesh_graph.get_chip_ids(MeshId{0}, MeshHostRankId(1)),
        MeshContainer<ChipId>(MeshShape(2, 2), std::vector<ChipId>{2, 3, 6, 7}));
}

TEST(MeshGraphValidation, TestT3k2x2MeshGraph) {
    const std::filesystem::path t3k_2x2_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_2x2_mesh_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(t3k_2x2_mesh_graph_desc_path);

    // This configuration has two meshes (id 0 and id 1)
    EXPECT_THAT(mesh_graph.get_mesh_ids(), ElementsAre(MeshId{0}, MeshId{1}));

    // Check host ranks for mesh 0 - single host rank 0
    const auto& host_ranks_mesh0 = mesh_graph.get_host_ranks(MeshId{0});
    EXPECT_EQ(host_ranks_mesh0, MeshContainer<MeshHostRankId>(MeshShape(1, 1), {MeshHostRankId(0)}));

    // Check host ranks for mesh 1 - single host rank 0
    const auto& host_ranks_mesh1 = mesh_graph.get_host_ranks(MeshId{1});
    EXPECT_EQ(host_ranks_mesh1, MeshContainer<MeshHostRankId>(MeshShape(1, 1), {MeshHostRankId(0)}));

    // Each mesh has a 2x2 board topology
    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{0}), MeshShape(2, 2));
    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{1}), MeshShape(2, 2));

    // Since there's only one host rank per mesh, mesh shape should be same
    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{0}, MeshHostRankId(0)), MeshShape(2, 2));
    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{1}, MeshHostRankId(0)), MeshShape(2, 2));

    // Check coordinate ranges
    EXPECT_EQ(mesh_graph.get_coord_range(MeshId{0}), MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 1)));
    EXPECT_EQ(mesh_graph.get_coord_range(MeshId{1}), MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 1)));

    // Since each mesh has only one host rank, the coord range should be the same
    EXPECT_EQ(
        mesh_graph.get_coord_range(MeshId{0}, MeshHostRankId(0)),
        MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 1)));
    EXPECT_EQ(
        mesh_graph.get_coord_range(MeshId{1}, MeshHostRankId(0)),
        MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 1)));

    // Check chip IDs - each mesh has 4 chips (2x2)
    EXPECT_EQ(
        mesh_graph.get_chip_ids(MeshId{0}), MeshContainer<ChipId>(MeshShape(2, 2), std::vector<ChipId>{0, 1, 2, 3}));
    EXPECT_EQ(
        mesh_graph.get_chip_ids(MeshId{1}), MeshContainer<ChipId>(MeshShape(2, 2), std::vector<ChipId>{0, 1, 2, 3}));

    // Check chip IDs per host rank
    EXPECT_EQ(
        mesh_graph.get_chip_ids(MeshId{0}, MeshHostRankId(0)),
        MeshContainer<ChipId>(MeshShape(2, 2), std::vector<ChipId>{0, 1, 2, 3}));
    EXPECT_EQ(
        mesh_graph.get_chip_ids(MeshId{1}, MeshHostRankId(0)),
        MeshContainer<ChipId>(MeshShape(2, 2), std::vector<ChipId>{0, 1, 2, 3}));

    // Check that the number of intra-mesh connections match the number of connections in the graph
    EXPECT_EQ(mesh_graph.get_intra_mesh_connectivity()[0][0].begin()->second.connected_chip_ids.size(), 2);
    EXPECT_EQ(mesh_graph.get_intra_mesh_connectivity()[0][0].size(), 2);
}

TEST(MeshGraphValidation, TestGetHostRankForChip) {
    // Test with dual host T3K configuration
    const std::filesystem::path t3k_dual_host_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_dual_host_mesh_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(t3k_dual_host_mesh_graph_desc_path);

    // Test valid chips for mesh 0
    // Based on the dual host configuration:
    // Host rank 0 controls chips 0, 1, 4, 5 (left board)
    // Host rank 1 controls chips 2, 3, 6, 7 (right board)
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 0), MeshHostRankId(0));
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 1), MeshHostRankId(0));
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 4), MeshHostRankId(0));
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 5), MeshHostRankId(0));

    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 2), MeshHostRankId(1));
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 3), MeshHostRankId(1));
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 6), MeshHostRankId(1));
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 7), MeshHostRankId(1));

    // Test invalid chip IDs (out of range)
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 8), std::nullopt);
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{0}, 100), std::nullopt);

    // Test invalid mesh ID
    EXPECT_EQ(mesh_graph.get_host_rank_for_chip(MeshId{1}, 0), std::nullopt);

    // Test with single host T3K configuration
    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/t3k_mesh_graph_descriptor.textproto";
    auto mesh_graph_single_host = make_mesh_graph(t3k_mesh_graph_desc_path);

    // In single host configuration, all chips should belong to host rank 0
    for (ChipId chip_id = 0; chip_id < 8; chip_id++) {
        EXPECT_EQ(mesh_graph_single_host.get_host_rank_for_chip(MeshId{0}, chip_id), MeshHostRankId(0));
    }

    // Test with 2x2 configuration (two separate meshes)
    const std::filesystem::path t3k_2x2_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_2x2_mesh_graph_descriptor.textproto";
    auto mesh_graph_2x2 = make_mesh_graph(t3k_2x2_mesh_graph_desc_path);

    // Each mesh has only one host rank (0)
    for (ChipId chip_id = 0; chip_id < 4; chip_id++) {
        EXPECT_EQ(mesh_graph_2x2.get_host_rank_for_chip(MeshId{0}, chip_id), MeshHostRankId(0));
        EXPECT_EQ(mesh_graph_2x2.get_host_rank_for_chip(MeshId{1}, chip_id), MeshHostRankId(0));
    }

    // Test invalid chip IDs for 2x2 configuration
    EXPECT_EQ(mesh_graph_2x2.get_host_rank_for_chip(MeshId{0}, 4), std::nullopt);
    EXPECT_EQ(mesh_graph_2x2.get_host_rank_for_chip(MeshId{1}, 4), std::nullopt);
}

TEST(MeshGraphValidation, TestExplicitShapeValidationNegative) {
    // Test that invalid shapes are properly rejected
    const std::filesystem::path invalid_shape_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_invalid_shape_mesh_graph_descriptor.textproto";

    // This should throw an exception due to incompatible shape
    EXPECT_THROW(make_mesh_graph(invalid_shape_mesh_graph_desc_path), std::exception);
}

namespace single_galaxy_constants {
constexpr std::uint32_t mesh_size = 32;  // 8x4 mesh
constexpr std::uint32_t mesh_row_size = 4;
constexpr std::uint32_t num_ports_per_side = 4;
constexpr std::uint32_t nw_fabric_id = 0;
constexpr std::uint32_t ne_fabric_id = 3;
constexpr std::uint32_t sw_fabric_id = 28;
constexpr std::uint32_t se_fabric_id = 31;
}  // namespace single_galaxy_constants

TEST(MeshGraphValidation, TestSingleGalaxyMesh) {
    using namespace single_galaxy_constants;
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_mesh_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(mesh_graph_desc_path);
    const auto& intra_mesh_connectivity = mesh_graph.get_intra_mesh_connectivity();

    EXPECT_EQ(intra_mesh_connectivity.size(), 1);

    EXPECT_EQ(intra_mesh_connectivity[0].size(), mesh_size);
    for (std::uint32_t i = 0; i < mesh_size; ++i) {
        int N = i - mesh_row_size;  // North neighbor
        int E = i + 1;              // East neighbor
        int S = i + mesh_row_size;  // South neighbor
        int W = i - 1;              // West neighbor

        auto row = i / mesh_row_size;
        auto col = i % mesh_row_size;
        int N_wrap = (i - mesh_row_size + mesh_size) % mesh_size;
        int E_wrap = (row * mesh_row_size) + ((col + 1) % mesh_row_size);
        int S_wrap = (i + mesh_row_size) % mesh_size;
        int W_wrap = (row * mesh_row_size) + ((col - 1 + mesh_row_size) % mesh_row_size);

        // _wrap represents the wrapped neighbor indices
        // if X == X_wrap, it means that the neighbor is within the mesh and should be connected
        // if not, the neighbour represents a wrap-around connection and should not be present in a MESH
        if (N == N_wrap) {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(N_wrap), 1);
            EXPECT_EQ(intra_mesh_connectivity[0][i].at(N_wrap).port_direction, RoutingDirection::N);
            EXPECT_EQ(
                intra_mesh_connectivity[0][i].at(N_wrap).connected_chip_ids,
                std::vector<ChipId>(num_ports_per_side, N_wrap));
        } else {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(N_wrap), 0);
        }
        if (E == E_wrap) {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(E_wrap), 1);
            EXPECT_EQ(intra_mesh_connectivity[0][i].at(E_wrap).port_direction, RoutingDirection::E);
            EXPECT_EQ(
                intra_mesh_connectivity[0][i].at(E_wrap).connected_chip_ids,
                std::vector<ChipId>(num_ports_per_side, E_wrap));
        } else {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(E_wrap), 0);
        }
        if (S == S_wrap) {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(S_wrap), 1);
            EXPECT_EQ(intra_mesh_connectivity[0][i].at(S_wrap).port_direction, RoutingDirection::S);
            EXPECT_EQ(
                intra_mesh_connectivity[0][i].at(S_wrap).connected_chip_ids,
                std::vector<ChipId>(num_ports_per_side, S_wrap));
        } else {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(S_wrap), 0);
        }
        if (W == W_wrap) {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(W_wrap), 1);
            EXPECT_EQ(intra_mesh_connectivity[0][i].at(W_wrap).port_direction, RoutingDirection::W);
            EXPECT_EQ(
                intra_mesh_connectivity[0][i].at(W_wrap).connected_chip_ids,
                std::vector<ChipId>(num_ports_per_side, W_wrap));
        } else {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(W_wrap), 0);
        }
    }
}

TEST(RoutingTableValidation, TestSingleGalaxyMesh) {
    using namespace single_galaxy_constants;
    // Testing XY dimension order routing, if algorithm changes we can remove this test
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_mesh_graph_descriptor.textproto";
    auto helper = make_routing_table_generator(mesh_graph_desc_path.string());
    const auto& intra_mesh_routing_table = helper->routing_table_generator->get_intra_mesh_table();

    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][nw_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][ne_fabric_id], RoutingDirection::E);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][sw_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][se_fabric_id], RoutingDirection::S);

    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][nw_fabric_id], RoutingDirection::W);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][ne_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][sw_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][se_fabric_id], RoutingDirection::S);

    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][nw_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][ne_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][sw_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][se_fabric_id], RoutingDirection::E);

    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][nw_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][ne_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][sw_fabric_id], RoutingDirection::W);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][se_fabric_id], RoutingDirection::C);
}

TEST(MeshGraphValidation, TestSingleGalaxyTorusXY) {
    using namespace single_galaxy_constants;
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_torus_xy_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(mesh_graph_desc_path);
    const auto& intra_mesh_connectivity = mesh_graph.get_intra_mesh_connectivity();

    EXPECT_EQ(intra_mesh_connectivity.size(), 1);

    EXPECT_EQ(intra_mesh_connectivity[0].size(), mesh_size);
    for (std::uint32_t i = 0; i < mesh_size; ++i) {
        auto row = i / mesh_row_size;
        auto col = i % mesh_row_size;
        int N_wrap = (i - mesh_row_size + mesh_size) % mesh_size;
        int E_wrap = (row * mesh_row_size) + ((col + 1) % mesh_row_size);
        int S_wrap = (i + mesh_row_size) % mesh_size;
        int W_wrap = (row * mesh_row_size) + ((col - 1 + mesh_row_size) % mesh_row_size);

        // _wrap represents the wrapped neighbor indices
        // check all neighbors including wrap-around connections are present in TORUS_XY
        EXPECT_EQ(intra_mesh_connectivity[0][i].count(N_wrap), 1);
        EXPECT_EQ(intra_mesh_connectivity[0][i].at(N_wrap).port_direction, RoutingDirection::N);
        EXPECT_EQ(
            intra_mesh_connectivity[0][i].at(N_wrap).connected_chip_ids,
            std::vector<ChipId>(num_ports_per_side, N_wrap));
        EXPECT_EQ(intra_mesh_connectivity[0][i].count(E_wrap), 1);
        EXPECT_EQ(intra_mesh_connectivity[0][i].at(E_wrap).port_direction, RoutingDirection::E);
        EXPECT_EQ(
            intra_mesh_connectivity[0][i].at(E_wrap).connected_chip_ids,
            std::vector<ChipId>(num_ports_per_side, E_wrap));
        EXPECT_EQ(intra_mesh_connectivity[0][i].count(S_wrap), 1);
        EXPECT_EQ(intra_mesh_connectivity[0][i].at(S_wrap).port_direction, RoutingDirection::S);
        EXPECT_EQ(
            intra_mesh_connectivity[0][i].at(S_wrap).connected_chip_ids,
            std::vector<ChipId>(num_ports_per_side, S_wrap));
        EXPECT_EQ(intra_mesh_connectivity[0][i].count(W_wrap), 1);
        EXPECT_EQ(intra_mesh_connectivity[0][i].at(W_wrap).port_direction, RoutingDirection::W);
        EXPECT_EQ(
            intra_mesh_connectivity[0][i].at(W_wrap).connected_chip_ids,
            std::vector<ChipId>(num_ports_per_side, W_wrap));
    }
}

TEST(RoutingTableValidation, TestSingleGalaxyTorusXY) {
    using namespace single_galaxy_constants;
    // Testing XY dimension order routing, if algorithm changes we can remove this test
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_torus_xy_graph_descriptor.textproto";
    auto helper = make_routing_table_generator(mesh_graph_desc_path.string());
    const auto& intra_mesh_routing_table = helper->routing_table_generator->get_intra_mesh_table();

    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][nw_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][ne_fabric_id], RoutingDirection::W);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][sw_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][se_fabric_id], RoutingDirection::N);

    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][nw_fabric_id], RoutingDirection::E);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][ne_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][sw_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][se_fabric_id], RoutingDirection::N);

    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][nw_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][ne_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][sw_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][se_fabric_id], RoutingDirection::W);

    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][nw_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][ne_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][sw_fabric_id], RoutingDirection::E);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][se_fabric_id], RoutingDirection::C);
}

TEST(MeshGraphValidation, TestSingleGalaxyTorusX) {
    using namespace single_galaxy_constants;
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_torus_x_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(mesh_graph_desc_path);
    const auto& intra_mesh_connectivity = mesh_graph.get_intra_mesh_connectivity();

    EXPECT_EQ(intra_mesh_connectivity.size(), 1);

    EXPECT_EQ(intra_mesh_connectivity[0].size(), mesh_size);
    for (std::uint32_t i = 0; i < mesh_size; ++i) {
        int N = i - mesh_row_size;  // North neighbor
        int S = i + mesh_row_size;  // South neighbor
        auto row = i / mesh_row_size;
        auto col = i % mesh_row_size;
        int N_wrap = (i - mesh_row_size + mesh_size) % mesh_size;
        int E_wrap = (row * mesh_row_size) + ((col + 1) % mesh_row_size);
        int S_wrap = (i + mesh_row_size) % mesh_size;
        int W_wrap = (row * mesh_row_size) + ((col - 1 + mesh_row_size) % mesh_row_size);

        // _wrap represents the wrapped neighbor indices
        // if X == X_wrap, it means that the neighbor is within the mesh and should be connected
        // if not, the neighbour represents a wrap-around connection and should not be present
        // in a TORUS_X configuration, we expect wrap around for E/W directions
        EXPECT_EQ(intra_mesh_connectivity[0][i].count(E_wrap), 1);
        EXPECT_EQ(intra_mesh_connectivity[0][i].at(E_wrap).port_direction, RoutingDirection::E);
        EXPECT_EQ(
            intra_mesh_connectivity[0][i].at(E_wrap).connected_chip_ids,
            std::vector<ChipId>(num_ports_per_side, E_wrap));
        EXPECT_EQ(intra_mesh_connectivity[0][i].count(W_wrap), 1);
        EXPECT_EQ(intra_mesh_connectivity[0][i].at(W_wrap).port_direction, RoutingDirection::W);
        EXPECT_EQ(
            intra_mesh_connectivity[0][i].at(W_wrap).connected_chip_ids,
            std::vector<ChipId>(num_ports_per_side, W_wrap));
        if (N == N_wrap) {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(N_wrap), 1);
            EXPECT_EQ(intra_mesh_connectivity[0][i].at(N_wrap).port_direction, RoutingDirection::N);
            EXPECT_EQ(
                intra_mesh_connectivity[0][i].at(N_wrap).connected_chip_ids,
                std::vector<ChipId>(num_ports_per_side, N_wrap));
        } else {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(N_wrap), 0);
        }
        if (S == S_wrap) {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(S_wrap), 1);
            EXPECT_EQ(intra_mesh_connectivity[0][i].at(S_wrap).port_direction, RoutingDirection::S);
            EXPECT_EQ(
                intra_mesh_connectivity[0][i].at(S_wrap).connected_chip_ids,
                std::vector<ChipId>(num_ports_per_side, S_wrap));
        } else {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(S_wrap), 0);
        }
    }
}

TEST(RoutingTableValidation, TestSingleGalaxyTorusX) {
    using namespace single_galaxy_constants;
    // Testing XY dimension order routing, if algorithm changes we can remove this test
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_torus_x_graph_descriptor.textproto";
    auto helper = make_routing_table_generator(mesh_graph_desc_path.string());
    const auto& intra_mesh_routing_table = helper->routing_table_generator->get_intra_mesh_table();

    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][nw_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][ne_fabric_id], RoutingDirection::W);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][sw_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][se_fabric_id], RoutingDirection::S);

    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][nw_fabric_id], RoutingDirection::E);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][ne_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][sw_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][se_fabric_id], RoutingDirection::S);

    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][nw_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][ne_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][sw_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][se_fabric_id], RoutingDirection::W);

    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][nw_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][ne_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][sw_fabric_id], RoutingDirection::E);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][se_fabric_id], RoutingDirection::C);
}

TEST(MeshGraphValidation, TestSingleGalaxyTorusY) {
    using namespace single_galaxy_constants;
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_torus_y_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(mesh_graph_desc_path);
    const auto& intra_mesh_connectivity = mesh_graph.get_intra_mesh_connectivity();

    EXPECT_EQ(intra_mesh_connectivity.size(), 1);

    EXPECT_EQ(intra_mesh_connectivity[0].size(), mesh_size);
    for (std::uint32_t i = 0; i < mesh_size; ++i) {
        int E = i + 1;  // East neighbor
        int W = i - 1;  // West neighbor
        auto row = i / mesh_row_size;
        auto col = i % mesh_row_size;
        int N_wrap = (i - mesh_row_size + mesh_size) % mesh_size;
        int E_wrap = (row * mesh_row_size) + ((col + 1) % mesh_row_size);
        int S_wrap = (i + mesh_row_size) % mesh_size;
        int W_wrap = (row * mesh_row_size) + ((col - 1 + mesh_row_size) % mesh_row_size);

        // _wrap represents the wrapped neighbor indices
        // if X == X_wrap, it means that the neighbor is within the mesh and should be connected
        // if not, the neighbour represents a wrap-around connection and should not be present
        // in a TORUS_Y configuration, we expect wrap around for N/S directions
        EXPECT_EQ(intra_mesh_connectivity[0][i].count(N_wrap), 1);
        EXPECT_EQ(intra_mesh_connectivity[0][i].at(N_wrap).port_direction, RoutingDirection::N);
        EXPECT_EQ(
            intra_mesh_connectivity[0][i].at(N_wrap).connected_chip_ids,
            std::vector<ChipId>(num_ports_per_side, N_wrap));

        EXPECT_EQ(intra_mesh_connectivity[0][i].count(S_wrap), 1);
        EXPECT_EQ(intra_mesh_connectivity[0][i].at(S_wrap).port_direction, RoutingDirection::S);
        EXPECT_EQ(
            intra_mesh_connectivity[0][i].at(S_wrap).connected_chip_ids,
            std::vector<ChipId>(num_ports_per_side, S_wrap));
        if (E == E_wrap) {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(E_wrap), 1);
            EXPECT_EQ(intra_mesh_connectivity[0][i].at(E_wrap).port_direction, RoutingDirection::E);
            EXPECT_EQ(
                intra_mesh_connectivity[0][i].at(E_wrap).connected_chip_ids,
                std::vector<ChipId>(num_ports_per_side, E_wrap));
        } else {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(E_wrap), 0);
        }
        if (W == W_wrap) {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(W_wrap), 1);
            EXPECT_EQ(intra_mesh_connectivity[0][i].at(W_wrap).port_direction, RoutingDirection::W);
            EXPECT_EQ(
                intra_mesh_connectivity[0][i].at(W_wrap).connected_chip_ids,
                std::vector<ChipId>(num_ports_per_side, W_wrap));
        } else {
            EXPECT_EQ(intra_mesh_connectivity[0][i].count(W_wrap), 0);
        }
    }
}

TEST(RoutingTableValidation, TestSingleGalaxyTorusY) {
    using namespace single_galaxy_constants;
    // Testing XY dimension order routing, if algorithm changes we can remove this test
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_torus_y_graph_descriptor.textproto";
    auto helper = make_routing_table_generator(mesh_graph_desc_path.string());
    const auto& intra_mesh_routing_table = helper->routing_table_generator->get_intra_mesh_table();

    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][nw_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][ne_fabric_id], RoutingDirection::E);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][sw_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][nw_fabric_id][se_fabric_id], RoutingDirection::N);

    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][nw_fabric_id], RoutingDirection::W);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][ne_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][sw_fabric_id], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][ne_fabric_id][se_fabric_id], RoutingDirection::N);

    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][nw_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][ne_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][sw_fabric_id], RoutingDirection::C);
    EXPECT_EQ(intra_mesh_routing_table[0][sw_fabric_id][se_fabric_id], RoutingDirection::E);

    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][nw_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][ne_fabric_id], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][sw_fabric_id], RoutingDirection::W);
    EXPECT_EQ(intra_mesh_routing_table[0][se_fabric_id][se_fabric_id], RoutingDirection::C);
}

TEST(RoutingTableValidation, TestSingleGalaxyTorusXYTieBreakBalancesRings) {
    using namespace single_galaxy_constants;
    // Ties (destination halfway around a ring) are split by source parity, so all-to-all traffic loads every link of
    // an axis equally
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_torus_xy_graph_descriptor.textproto";
    auto helper = make_routing_table_generator(mesh_graph_desc_path.string());
    const auto& intra_mesh_routing_table = helper->routing_table_generator->get_intra_mesh_table();
    const auto& intra_mesh_connectivity = helper->mesh_graph->get_intra_mesh_connectivity();
    const auto chip_at = [](std::uint32_t row, std::uint32_t col) { return (row * mesh_row_size) + col; };

    EXPECT_EQ(intra_mesh_routing_table[0][chip_at(0, 0)][chip_at(4, 0)], RoutingDirection::N);
    EXPECT_EQ(intra_mesh_routing_table[0][chip_at(1, 0)][chip_at(5, 0)], RoutingDirection::S);
    EXPECT_EQ(intra_mesh_routing_table[0][chip_at(0, 0)][chip_at(0, 2)], RoutingDirection::E);
    EXPECT_EQ(intra_mesh_routing_table[0][chip_at(0, 1)][chip_at(0, 3)], RoutingDirection::W);

    // Walk every route; the longest minimal one is 4 NS + 2 EW hops
    constexpr std::uint32_t max_hops = 6;
    std::map<std::pair<ChipId, RoutingDirection>, std::uint32_t> link_load;
    for (ChipId src = 0; src < mesh_size; src++) {
        for (ChipId dst = 0; dst < mesh_size; dst++) {
            ChipId curr = src;
            for (std::uint32_t hops = 0; curr != dst && hops < max_hops; hops++) {
                const auto direction = intra_mesh_routing_table[0][curr][dst];
                link_load[{curr, direction}]++;
                const auto& neighbors = intra_mesh_connectivity[0][curr];
                const auto next = std::find_if(neighbors.begin(), neighbors.end(), [&](const auto& neighbor) {
                    return neighbor.second.port_direction == direction;
                });
                ASSERT_NE(next, neighbors.end());
                curr = next->first;
            }
            ASSERT_EQ(curr, dst) << src << " -> " << dst;
        }
    }

    // An NS link carries 8-ring all-to-all load (8) per destination column, an EW link 4-ring load (2) per source
    // row. These totals equal the sum of minimal route lengths, so they also show every route is minimal.
    EXPECT_EQ(link_load.size(), mesh_size * 4);
    for (const auto& [link, load] : link_load) {
        const bool is_ew = link.second == RoutingDirection::E || link.second == RoutingDirection::W;
        EXPECT_EQ(load, is_ew ? 2 * (mesh_size / mesh_row_size) : 8 * mesh_row_size)
            << "chip " << link.first << " " << enchantum::to_string(link.second);
    }
}

TEST(MeshGraphValidation, TestDualGalaxyMeshGraph) {
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/dual_galaxy_mesh_graph_descriptor.textproto";
    auto mesh_graph_desc = make_mesh_graph(mesh_graph_desc_path);
    EXPECT_EQ(
        mesh_graph_desc.get_coord_range(MeshId{0}, MeshHostRankId(0)),
        MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(7, 3)));
    EXPECT_EQ(
        mesh_graph_desc.get_coord_range(MeshId{0}, MeshHostRankId(1)),
        MeshCoordinateRange(MeshCoordinate(0, 4), MeshCoordinate(7, 7)));
}

TEST(MeshGraphValidation, TestSingleGalaxy1x32MeshGraph) {
    const std::filesystem::path galaxy_6u_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/galaxy_1x32_mesh_graph_descriptor.textproto";
    auto mesh_graph_desc = make_mesh_graph(galaxy_6u_mesh_graph_desc_path);

    // Verify the mesh has correct topology for 1x32 Galaxy configuration
    EXPECT_EQ(
        mesh_graph_desc.get_coord_range(MeshId{0}, MeshHostRankId(0)),
        MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(0, 31)));

    // Verify mesh shape is 1x32
    EXPECT_EQ(mesh_graph_desc.get_mesh_shape(MeshId{0}), MeshShape(1, 32));

    // Verify there's only one mesh
    EXPECT_EQ(mesh_graph_desc.get_mesh_ids().size(), 1);
    EXPECT_EQ(mesh_graph_desc.get_mesh_ids()[0], MeshId{0});
}

// Black hole tests for p150, p100, p150 x8
TEST(MeshGraphValidation, TestP150BlackHoleMeshGraph) {
    const std::filesystem::path p150_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(p150_mesh_graph_desc_path);

    EXPECT_THAT(mesh_graph.get_mesh_ids(), ElementsAre(MeshId{0}));
    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{0}), MeshShape(1, 1));
    EXPECT_EQ(mesh_graph.get_coord_range(MeshId{0}), MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(0, 0)));

    // Check chip IDs - single chip
    EXPECT_EQ(mesh_graph.get_chip_ids(MeshId{0}), MeshContainer<ChipId>(MeshShape(1, 1), std::vector<ChipId>{0}));
}

TEST_F(ControlPlaneFixture, TestP150BlackHoleControlPlaneInit) {
    const std::filesystem::path p150_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto";
    [[maybe_unused]] auto control_plane = make_control_plane(p150_mesh_graph_desc_path);
}

TEST(MeshGraphValidation, TestP100BlackHoleMeshGraph) {
    const std::filesystem::path p100_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/p100_mesh_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(p100_mesh_graph_desc_path);

    EXPECT_THAT(mesh_graph.get_mesh_ids(), ElementsAre(MeshId{0}));
    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{0}), MeshShape(1, 1));
    EXPECT_EQ(mesh_graph.get_coord_range(MeshId{0}), MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(0, 0)));

    // Check chip IDs - single chip
    EXPECT_EQ(mesh_graph.get_chip_ids(MeshId{0}), MeshContainer<ChipId>(MeshShape(1, 1), std::vector<ChipId>{0}));
}

TEST_F(ControlPlaneFixture, TestP100BlackHoleControlPlaneInit) {
    const std::filesystem::path p100_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/p100_mesh_graph_descriptor.textproto";
    [[maybe_unused]] auto control_plane = make_control_plane(p100_mesh_graph_desc_path);
}

TEST(MeshGraphValidation, TestP150X8BlackHoleMeshGraph) {
    const std::filesystem::path p150_x8_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/p150_x8_mesh_graph_descriptor.textproto";
    auto mesh_graph = make_mesh_graph(p150_x8_mesh_graph_desc_path);

    EXPECT_THAT(mesh_graph.get_mesh_ids(), ElementsAre(MeshId{0}));
    EXPECT_EQ(mesh_graph.get_mesh_shape(MeshId{0}), MeshShape(2, 4));
    EXPECT_EQ(mesh_graph.get_coord_range(MeshId{0}), MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 3)));

    // Check chip IDs - 8 chips in 2x4 configuration
    EXPECT_EQ(
        mesh_graph.get_chip_ids(MeshId{0}),
        MeshContainer<ChipId>(MeshShape(2, 4), std::vector<ChipId>{0, 1, 2, 3, 4, 5, 6, 7}));
}

TEST_F(ControlPlaneFixture, TestP150X8BlackHoleControlPlaneInit) {
    const std::filesystem::path p150_x8_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/p150_x8_mesh_graph_descriptor.textproto";
    [[maybe_unused]] auto control_plane = make_control_plane(p150_x8_mesh_graph_desc_path);
}

TEST_F(ControlPlaneFixture, TestP150X8BlackHoleFabricRoutes) {
    const std::filesystem::path p150_x8_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/p150_x8_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(p150_x8_mesh_graph_desc_path);

    // Test routing between different chips in the 2x4 mesh
    auto valid_chans = control_plane->get_valid_eth_chans_on_routing_plane(FabricNodeId(MeshId{0}, 0), 0);
    EXPECT_GT(valid_chans.size(), 0);
    for (auto chan : valid_chans) {
        auto path = control_plane->get_fabric_route(FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 7), chan);
        EXPECT_EQ(!path.empty(), true);
    }
}

// Test that FabricConfig can restrict torus topology to mesh (ignore wrap-around links)
TEST(MeshGraphValidation, TestFabricConfigOverrideTorusToMesh) {
    using namespace single_galaxy_constants;
    // Use existing torus XY MGD - this MGD has physical wrap-around connections
    const std::filesystem::path torus_mgd_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_torus_xy_graph_descriptor.textproto";

    // Test 1: Without FabricConfig - should respect dim_types (RING = torus with wrap-around)
    {
        auto mesh_graph_no_override = make_mesh_graph(torus_mgd_path);
        const auto& connectivity = mesh_graph_no_override.get_intra_mesh_connectivity();

        // In torus, NW corner (chip 0) should have wrap-around connections
        const auto& nw_connections = connectivity[0][nw_fabric_id];
        // Should have all 4 directions due to wrap-around
        EXPECT_GT(nw_connections.size(), 2);  // More than just E and S
        // Check wrap-around exists (W and N)
        EXPECT_GT(nw_connections.count(3), 0);  // Has W connection (wrap-around)
    }

    // Test 2: With FabricConfig=FABRIC_2D - should restrict to mesh (ignore wrap-around links)
    {
        auto mesh_graph_override = make_mesh_graph(torus_mgd_path, tt::tt_fabric::FabricConfig::FABRIC_2D);
        const auto& connectivity = mesh_graph_override.get_intra_mesh_connectivity();

        // In mesh mode, NW corner should only have E and S connections (ignore wrap-around)
        const auto& nw_connections = connectivity[0][nw_fabric_id];
        EXPECT_EQ(nw_connections.size(), 2);    // Only E and S
        EXPECT_EQ(nw_connections.count(3), 0);  // No W connection (wrap-around ignored)
    }
}

// Test that FabricConfig cannot create topology that doesn't physically exist (mesh→torus)
TEST(MeshGraphValidation, TestFabricConfigInvalidMeshToTorus) {
    using namespace single_galaxy_constants;
    // Use existing mesh MGD - this MGD does NOT have physical wrap-around connections
    const std::filesystem::path mesh_mgd_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/single_galaxy_mesh_graph_descriptor.textproto";

    // Attempting to override mesh to torus should throw - cannot create connections that don't exist
    EXPECT_THROW(
        { auto mesh_graph_invalid = make_mesh_graph(mesh_mgd_path, tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY); },
        std::runtime_error);
}

TEST_F(ControlPlaneFixture, TestSerializeEthCoordinatesToFile) {
    const std::filesystem::path t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/t3k_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(t3k_mesh_graph_desc_path);

    // Get mesh shape to compute expected coordinates
    // t3k_mesh_graph_descriptor has device_topology { dims: [ 2, 4 ] } = 2 rows, 4 columns
    const auto& mesh_graph = control_plane->get_mesh_graph();
    MeshId mesh_id{0};
    MeshShape mesh_shape = mesh_graph.get_mesh_shape(mesh_id);
    EXPECT_EQ(mesh_shape[0], 2) << "Mesh should have 2 rows";
    EXPECT_EQ(mesh_shape[1], 4) << "Mesh should have 4 columns";
    EXPECT_EQ(mesh_shape.mesh_size(), 8) << "Mesh should have 8 chips total";

    // Create a TopologyMapper for testing (similar to RoutingTableGeneratorTestHelper)
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const auto& distributed_context = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    auto psd = tt::tt_metal::run_physical_system_discovery(
        *cluster.get_cluster_desc(), distributed_context, rtoptions.get_target_device());
    auto physical_system_descriptor = std::make_unique<tt::tt_metal::PhysicalSystemDescriptor>(std::move(psd));

    const tt::tt_fabric::MeshId bound_mesh_id = mesh_id;
    const tt::tt_fabric::MeshHostRankId bound_host_rank = tt::tt_fabric::MeshHostRankId{0};

    auto topology_mapper = std::make_unique<tt::tt_fabric::TopologyMapper>(
        cluster, *distributed_context, mesh_graph, *physical_system_descriptor, bound_mesh_id, bound_host_rank);

    // Create a temporary directory for the output file
    std::filesystem::path temp_dir = std::filesystem::temp_directory_path() / "test_eth_coords";
    std::filesystem::create_directories(temp_dir);

    // Serialize coordinates to file using the fabric_host_utils function
    int rank = *distributed_context->rank();
    std::filesystem::path output_file =
        temp_dir / ("physical_chip_mesh_coordinate_mapping_" + std::to_string(rank) + ".yaml");
    tt::tt_fabric::serialize_mesh_coordinates_to_file(*topology_mapper, output_file);

    // Verify the file was created
    EXPECT_TRUE(std::filesystem::exists(output_file)) << "Output file should exist: " << output_file;

    // Read and verify the file contents
    YAML::Node yaml_file = YAML::LoadFile(output_file.string());
    EXPECT_TRUE(yaml_file["chips"]) << "File should contain 'chips' key";

    const auto& chips_node = yaml_file["chips"];
    EXPECT_TRUE(chips_node.IsMap()) << "'chips' should be a map";

    // Get the mapping from topology mapper to verify physical chip IDs
    const auto& mapping = topology_mapper->get_local_logical_mesh_chip_id_to_physical_chip_id_mapping();

    // Verify that we have the correct number of chips
    EXPECT_EQ(chips_node.size(), mapping.size()) << "Should have " << mapping.size() << " chips in the file";

    // Verify coordinates for each physical chip ID match expected mesh coordinates
    for (const auto& [fabric_node_id, physical_chip_id] : mapping) {
        EXPECT_TRUE(chips_node[physical_chip_id])
            << "Physical chip " << physical_chip_id << " should exist in the file";

        const auto& coord_array = chips_node[physical_chip_id];
        ChipId logical_chip_id = fabric_node_id.chip_id;
        MeshCoordinate expected_coord = mesh_graph.chip_to_coordinate(fabric_node_id.mesh_id, logical_chip_id);

        // Verify coordinate values match expected mesh coordinates
        for (size_t dim = 0; dim < expected_coord.dims(); ++dim) {
            uint32_t actual_coord = coord_array[dim].as<uint32_t>();
            EXPECT_EQ(actual_coord, expected_coord[dim])
                << "Physical chip " << physical_chip_id << " (logical chip " << logical_chip_id << ") coordinate["
                << dim << "] should be " << expected_coord[dim] << ", got " << actual_coord;
        }
    }

    // Clean up
    std::filesystem::remove_all(temp_dir);
}

namespace {

struct Sp5BlitzPipelineStage {
    std::size_t stage_index;
    MeshCoordinate entry_node_coord;
    MeshCoordinate exit_node_coord;
};

// Split out of TEST_F to satisfy clang-tidy readability-function-cognitive-complexity for TestBody.
// NOLINTNEXTLINE(readability-function-cognitive-complexity) -- consolidated pipeline validation checks
void validate_sp5_blitz_decode_pipeline_stages(
    const tt::tt_fabric::ControlPlane& control_plane,
    const tt::tt_fabric::MeshGraph& mesh_graph,
    const std::vector<MeshId>& mesh_ids,
    const std::vector<Sp5BlitzPipelineStage>& stages) {
    const auto num_meshes = mesh_ids.size();

    auto coord_str = [](const MeshCoordinate& c) { return fmt::format("({}, {})", c[0], c[1]); };

    ASSERT_EQ(stages.size(), num_meshes + 1) << "Expected " << (num_meshes + 1) << " stages (num_meshes=" << num_meshes
                                             << " + 1 loopback), got " << stages.size();

    // 1. No stage has identical entry and exit coords
    for (std::size_t i = 0; i < stages.size(); i++) {
        const auto& s = stages[i];
        EXPECT_NE(s.entry_node_coord, s.exit_node_coord)
            << "Stage [" << i << "] (stage_index=" << s.stage_index << ") has identical entry and exit coords "
            << coord_str(s.entry_node_coord);
    }

    // 2. No coord is reused across stages
    std::set<std::pair<std::size_t, std::pair<uint32_t, uint32_t>>> used_coords;
    for (std::size_t i = 0; i < stages.size(); i++) {
        const auto& s = stages[i];
        auto entry_key = std::make_pair(s.stage_index, std::make_pair(s.entry_node_coord[0], s.entry_node_coord[1]));
        auto exit_key = std::make_pair(s.stage_index, std::make_pair(s.exit_node_coord[0], s.exit_node_coord[1]));
        EXPECT_TRUE(used_coords.insert(entry_key).second)
            << "Stage [" << i << "] entry coord " << coord_str(s.entry_node_coord) << " (stage_index=" << s.stage_index
            << ") overlaps with a previous stage";
        EXPECT_TRUE(used_coords.insert(exit_key).second)
            << "Stage [" << i << "] exit coord " << coord_str(s.exit_node_coord) << " (stage_index=" << s.stage_index
            << ") overlaps with a previous stage";
    }

    // 2b. Entry/exit fabric nodes chosen for the pipeline are not reused across stages.
    std::unordered_set<FabricNodeId> used_fabric_nodes;
    used_fabric_nodes.reserve(stages.size() * 2);
    for (std::size_t i = 0; i < stages.size(); i++) {
        const auto& s = stages[i];
        MeshId mesh_id{static_cast<uint32_t>(s.stage_index)};
        FabricNodeId entry_fn(mesh_id, mesh_graph.coordinate_to_chip(mesh_id, s.entry_node_coord));
        FabricNodeId exit_fn(mesh_id, mesh_graph.coordinate_to_chip(mesh_id, s.exit_node_coord));
        EXPECT_TRUE(used_fabric_nodes.insert(entry_fn).second)
            << "Stage [" << i << "] entry fabric node " << entry_fn << " is reused across stages";
        EXPECT_TRUE(used_fabric_nodes.insert(exit_fn).second)
            << "Stage [" << i << "] exit fabric node " << exit_fn << " is reused across stages";
    }

    // 3a. Each stage entry and exit must have at least one active fabric ethernet channel (none empty).
    for (std::size_t i = 0; i < stages.size(); i++) {
        const auto& s = stages[i];
        MeshId mesh_id{static_cast<uint32_t>(s.stage_index)};
        FabricNodeId entry_fn(mesh_id, mesh_graph.coordinate_to_chip(mesh_id, s.entry_node_coord));
        FabricNodeId exit_fn(mesh_id, mesh_graph.coordinate_to_chip(mesh_id, s.exit_node_coord));
        EXPECT_FALSE(control_plane.get_active_fabric_eth_channels(entry_fn).empty())
            << "Stage [" << i << "] entry fabric node " << entry_fn << " has no active fabric ethernet channels";
        EXPECT_FALSE(control_plane.get_active_fabric_eth_channels(exit_fn).empty())
            << "Stage [" << i << "] exit fabric node " << exit_fn << " has no active fabric ethernet channels";
    }

    // 3. Consecutive inter-mesh stages are physically connected
    for (std::size_t i = 0; i < stages.size() - 1; i++) {
        const auto& curr = stages[i];
        const auto& next = stages[i + 1];

        auto curr_mesh_id = MeshId{static_cast<uint32_t>(curr.stage_index)};
        auto next_mesh_id = MeshId{static_cast<uint32_t>(next.stage_index)};

        if (curr_mesh_id == next_mesh_id) {
            continue;
        }

        auto exit_chip_id = mesh_graph.coordinate_to_chip(curr_mesh_id, curr.exit_node_coord);
        auto entry_chip_id = mesh_graph.coordinate_to_chip(next_mesh_id, next.entry_node_coord);
        FabricNodeId exit_fn(curr_mesh_id, exit_chip_id);
        FabricNodeId entry_fn(next_mesh_id, entry_chip_id);

        auto pairs =
            control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(curr_mesh_id, next_mesh_id);

        bool found = std::any_of(
            pairs.begin(), pairs.end(), [&](const auto& p) { return p.first == exit_fn && p.second == entry_fn; });
        EXPECT_TRUE(found) << "Stages [" << i << "]->[" << (i + 1) << "]: exit (M" << *curr_mesh_id << "D"
                           << exit_chip_id << ") coord " << coord_str(curr.exit_node_coord)
                           << " is not physically connected to entry (M" << *next_mesh_id << "D" << entry_chip_id
                           << ") coord " << coord_str(next.entry_node_coord);
    }

    using EthDir = tt::tt_fabric::eth_chan_directions;
    auto is_z_eth_dir = [](EthDir d) { return d == EthDir::Z; };
    auto is_nesw_eth_dir = [](EthDir d) {
        return d == EthDir::NORTH || d == EthDir::SOUTH || d == EthDir::EAST || d == EthDir::WEST;
    };
    auto eth_dirs_match_kind = [&](EthDir a, EthDir b) {
        return (is_z_eth_dir(a) && is_z_eth_dir(b)) || (is_nesw_eth_dir(a) && is_nesw_eth_dir(b));
    };
    auto eth_chan_dir_cstr = [](EthDir d) -> const char* {
        switch (d) {
            case EthDir::EAST: return "EAST";
            case EthDir::WEST: return "WEST";
            case EthDir::NORTH: return "NORTH";
            case EthDir::SOUTH: return "SOUTH";
            case EthDir::Z: return "Z";
            default: return "UNKNOWN";
        }
    };

    // 3b. Stage exit -> next stage entry (full ring): Z-Z or NESW-NESW on each fabric hop.
    for (std::size_t i = 0; i < stages.size(); i++) {
        const auto& stage = stages[i];
        const std::size_t next_i = (i + 1) % stages.size();
        const auto& next_stage = stages[next_i];

        MeshId mesh_id{static_cast<uint32_t>(stage.stage_index)};
        MeshId next_mesh_id{static_cast<uint32_t>(next_stage.stage_index)};
        FabricNodeId exit_fn(mesh_id, mesh_graph.coordinate_to_chip(mesh_id, stage.exit_node_coord));
        FabricNodeId next_entry_fn(
            next_mesh_id, mesh_graph.coordinate_to_chip(next_mesh_id, next_stage.entry_node_coord));

        bool saw_hop = false;
        for (const auto& [src_chan, src_dir] : control_plane.get_active_fabric_eth_channels(exit_fn)) {
            auto [peer_fn, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(exit_fn, src_chan);
            if (peer_fn != next_entry_fn) {
                continue;
            }
            saw_hop = true;
            EthDir dst_dir = control_plane.get_eth_chan_direction(peer_fn, static_cast<int>(peer_chan));
            EXPECT_TRUE(eth_dirs_match_kind(src_dir, dst_dir))
                << "Stages [" << i << "] exit -> [" << next_i << "] entry: ethernet direction mismatch " << exit_fn
                << " -> " << next_entry_fn << " (src_chan=" << static_cast<int>(src_chan)
                << " src_dir=" << static_cast<int>(src_dir) << ", peer_chan=" << static_cast<int>(peer_chan)
                << " dst_dir=" << static_cast<int>(dst_dir) << ")";
        }
        EXPECT_TRUE(saw_hop) << "Stages [" << i << "] exit " << exit_fn << " has no fabric ethernet hop to stage ["
                             << next_i << "] entry " << next_entry_fn;
    }

    // 4. Loopback stage must differ from stage 0
    const auto& stage_0 = stages[0];
    const auto& loopback = stages.back();
    EXPECT_TRUE(
        loopback.entry_node_coord != stage_0.entry_node_coord || loopback.exit_node_coord != stage_0.exit_node_coord)
        << "Loopback stage has identical entry/exit as stage 0: entry=" << coord_str(loopback.entry_node_coord)
        << ", exit=" << coord_str(loopback.exit_node_coord);

    const auto& psd = control_plane.get_physical_system_descriptor();
    const auto& topology_mapper = control_plane.get_topology_mapper();

    auto psd_has_direct_eth_link = [&](const FabricNodeId& a, const FabricNodeId& b) {
        auto asic_a = topology_mapper.get_asic_id_from_fabric_node_id(a);
        auto asic_b = topology_mapper.get_asic_id_from_fabric_node_id(b);
        if (!psd.get_eth_connections(asic_a, asic_b).empty()) {
            return true;
        }
        return !psd.get_eth_connections(asic_b, asic_a).empty();
    };

    // Every control-plane inter-mesh (exit, entry) pair: PSD shows a direct eth edge, and port directions match (Z-Z or
    // NESW-NESW) on each mapped hop.
    for (std::size_t i = 0; i < num_meshes; i++) {
        for (std::size_t j = 0; j < num_meshes; j++) {
            if (i == j) {
                continue;
            }
            MeshId src_mesh = mesh_ids[i];
            MeshId dst_mesh = mesh_ids[j];
            auto pairs = control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src_mesh, dst_mesh);
            for (const auto& [exit_fn, entry_fn] : pairs) {
                EXPECT_TRUE(psd_has_direct_eth_link(exit_fn, entry_fn))
                    << "PhysicalSystemDescriptor: no direct ethernet edge between ASICs for exit " << exit_fn
                    << " and entry " << entry_fn;

                bool saw_exit_to_entry_hop = false;
                for (const auto& [src_chan, src_dir] : control_plane.get_active_fabric_eth_channels(exit_fn)) {
                    auto [peer_fn, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(exit_fn, src_chan);
                    if (peer_fn != entry_fn) {
                        continue;
                    }
                    saw_exit_to_entry_hop = true;
                    EthDir dst_dir = control_plane.get_eth_chan_direction(peer_fn, static_cast<int>(peer_chan));
                    EXPECT_TRUE(eth_dirs_match_kind(src_dir, dst_dir))
                        << "Inter-mesh direction mismatch for exit " << exit_fn << " -> entry " << entry_fn
                        << " (src_chan=" << static_cast<int>(src_chan) << " src_dir=" << static_cast<int>(src_dir)
                        << ", peer_chan=" << static_cast<int>(peer_chan) << " dst_dir=" << static_cast<int>(dst_dir)
                        << ")";
                }
                EXPECT_TRUE(saw_exit_to_entry_hop)
                    << "No active fabric ethernet channel maps exit " << exit_fn << " to entry " << entry_fn;
            }
        }
    }

    // Pipeline ring: each stage exit must be PSD-adjacent to the next stage entry (includes intra-mesh loopback).
    for (std::size_t i = 0; i < stages.size(); i++) {
        const auto& stage = stages[i];
        MeshId mesh_id{static_cast<uint32_t>(stage.stage_index)};
        FabricNodeId exit_fn(mesh_id, mesh_graph.coordinate_to_chip(mesh_id, stage.exit_node_coord));

        const std::size_t next_i = (i + 1) % stages.size();
        const auto& next_stage = stages[next_i];
        MeshId next_mesh_id{static_cast<uint32_t>(next_stage.stage_index)};
        FabricNodeId next_entry_fn(
            next_mesh_id, mesh_graph.coordinate_to_chip(next_mesh_id, next_stage.entry_node_coord));

        EXPECT_TRUE(psd_has_direct_eth_link(exit_fn, next_entry_fn))
            << "Stage [" << i << "] exit " << exit_fn << " -> stage [" << next_i << "] entry " << next_entry_fn
            << " has no direct PSD ethernet edge";
    }

    // Inter-mesh link counts: symmetric between mesh directions; every MGD-declared pair must have at least one
    // channel.
    for (std::size_t i = 0; i < num_meshes; i++) {
        for (std::size_t j = i + 1; j < num_meshes; j++) {
            std::size_t n_ij =
                control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(mesh_ids[i], mesh_ids[j])
                    .size();
            std::size_t n_ji =
                control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(mesh_ids[j], mesh_ids[i])
                    .size();
            EXPECT_EQ(n_ij, n_ji) << "Asymmetric inter-mesh pair count between M" << *mesh_ids[i] << " and M"
                                  << *mesh_ids[j] << " (" << n_ij << " vs " << n_ji << ")";
        }
    }

    const auto& requested_intermesh_connections = mesh_graph.get_requested_intermesh_connections();
    const auto& requested_intermesh_ports = mesh_graph.get_requested_intermesh_ports();

    if (!requested_intermesh_ports.empty()) {
        for (const auto& [src_u, dst_map] : requested_intermesh_ports) {
            for (const auto& kv : dst_map) {
                std::uint32_t dst_u = kv.first;
                std::size_t actual =
                    control_plane
                        .get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(MeshId{src_u}, MeshId{dst_u})
                        .size();
                EXPECT_GT(actual, 0u) << "No inter-mesh channels from M" << src_u << " to M" << dst_u
                                      << " (strict MGD declares this link)";
            }
        }
    } else {
        for (const auto& [src_u, dst_map] : requested_intermesh_connections) {
            for (const auto& kv : dst_map) {
                std::uint32_t dst_u = kv.first;
                std::size_t actual =
                    control_plane
                        .get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(MeshId{src_u}, MeshId{dst_u})
                        .size();
                EXPECT_GT(actual, 0u) << "No inter-mesh channels from M" << src_u << " to M" << dst_u
                                      << " (relaxed MGD declares this link)";
            }
        }
    }

    // ===== Comprehensive inter-mesh router configuration validation =====
    //
    // The following checks catch the class of bugs where the controller's Z-port
    // promotion/demotion and the host-side reconciliation disagree on which physical
    // ethernet channel should carry each inter-mesh connection.

    // (A) Per-chip Z-direction uniqueness: a chip may only use the Z direction toward
    //     ONE neighbor mesh. If find_available_z_port steals a Z port from mesh pair A
    //     for mesh pair B, mesh pair A gets dropped by the can_chip_use_z_for_mesh
    //     safety check. But if reconciliation doesn't fix the mapping, the router ends
    //     up on mesh pair A's cable while the controller thinks it's on mesh pair B's.
    //     Verify that per chip, all Z-direction inter-mesh channels go to the same mesh.
    {
        // map: (mesh_id, chip_id) -> set of neighbor mesh_ids reached via Z
        std::map<std::pair<uint32_t, ChipId>, std::set<uint32_t>> chip_z_neighbors;

        for (std::size_t i = 0; i < num_meshes; i++) {
            for (std::size_t j = 0; j < num_meshes; j++) {
                if (i == j) {
                    continue;
                }
                MeshId src_mesh = mesh_ids[i];
                MeshId dst_mesh = mesh_ids[j];
                auto pairs =
                    control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src_mesh, dst_mesh);
                for (const auto& [exit_fn, entry_fn] : pairs) {
                    for (const auto& [src_chan, src_dir] : control_plane.get_active_fabric_eth_channels(exit_fn)) {
                        auto [peer_fn, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(exit_fn, src_chan);
                        if (peer_fn != entry_fn) {
                            continue;
                        }
                        if (src_dir == EthDir::Z) {
                            chip_z_neighbors[{*src_mesh, exit_fn.chip_id}].insert(*dst_mesh);
                        }
                    }
                }
            }
        }

        for (const auto& [chip_key, neighbor_meshes] : chip_z_neighbors) {
            EXPECT_LE(neighbor_meshes.size(), 1u)
                << "Chip " << chip_key.second << " in mesh " << chip_key.first
                << " has Z-direction connections to multiple neighbor meshes: " <<
                [&]() {
                    std::string s;
                    for (auto m : neighbor_meshes) {
                        if (!s.empty()) {
                            s += ", ";
                        }
                        s += "M" + std::to_string(m);
                    }
                    return s;
                }()
                << ". This violates the one-Z-neighbor-per-chip invariant and indicates "
                   "a bug in Z-port promotion/reconciliation.";
        }
    }

    // (B) Per-mesh-pair channel count: every MGD-declared connection should have at
    //     least the requested number of channels. Dropped connections (from unresolved
    //     Z/non-Z mismatches or stolen-port fallout) reduce this count.
    if (!requested_intermesh_ports.empty()) {
        for (const auto& [src_u, dst_map] : requested_intermesh_ports) {
            for (const auto& kv : dst_map) {
                std::uint32_t dst_u = kv.first;
                std::size_t actual =
                    control_plane
                        .get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(MeshId{src_u}, MeshId{dst_u})
                        .size();
                std::size_t requested = 0;
                for (const auto& port : kv.second) {
                    requested += std::get<2>(port);
                }
                EXPECT_GE(actual, requested)
                    << "Mesh pair M" << src_u << " -> M" << dst_u << " has " << actual
                    << " inter-mesh channels but MGD requests " << requested
                    << ". Connections may have been dropped during Z/non-Z mismatch resolution.";
            }
        }
    } else {
        // RELAXED mode: the MGD channel count is a best-effort target, not a hard
        // requirement.  The physical topology may have fewer cables than requested.
        // Only verify that at least one channel exists per declared pair.
        for (const auto& [src_u, dst_map] : requested_intermesh_connections) {
            for (const auto& kv : dst_map) {
                std::uint32_t dst_u = kv.first;
                std::size_t actual =
                    control_plane
                        .get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(MeshId{src_u}, MeshId{dst_u})
                        .size();
                EXPECT_GT(actual, 0u) << "Mesh pair M" << src_u << " -> M" << dst_u
                                      << " has 0 inter-mesh channels (relaxed MGD declares this link)";
            }
        }
    }

    // (C) Router symmetry: for every inter-mesh (exit, entry) pair, both sides must
    //     have active router channels on the matching physical ethernet channels.
    //     This is the core check for the stolen-Z-port bug: if find_available_z_port
    //     steals a Z port_id from mesh pair A for mesh pair B, and reconciliation
    //     doesn't fix the mapping, the exit side has a router on mesh pair A's cable
    //     (whose peer was dropped) while mesh pair B's cable has no router (but the
    //     peer expects one). Both sides hang at STARTED.
    for (std::size_t i = 0; i < num_meshes; i++) {
        for (std::size_t j = 0; j < num_meshes; j++) {
            if (i == j) {
                continue;
            }
            MeshId src_mesh = mesh_ids[i];
            MeshId dst_mesh = mesh_ids[j];
            auto pairs = control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src_mesh, dst_mesh);
            for (const auto& [exit_fn, entry_fn] : pairs) {
                bool exit_has_channel_to_entry = false;
                for (const auto& [src_chan, src_dir] : control_plane.get_active_fabric_eth_channels(exit_fn)) {
                    auto [peer_fn, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(exit_fn, src_chan);
                    if (peer_fn != entry_fn) {
                        continue;
                    }
                    exit_has_channel_to_entry = true;

                    // (C1) Peer must have a matching active router on the same channel
                    auto entry_channels = control_plane.get_active_fabric_eth_channels(entry_fn);
                    bool entry_has_matching_channel = false;
                    for (const auto& [entry_chan, entry_dir] : entry_channels) {
                        if (entry_chan == peer_chan) {
                            entry_has_matching_channel = true;
                            break;
                        }
                    }
                    EXPECT_TRUE(entry_has_matching_channel)
                        << "Router symmetry violation: exit " << exit_fn << " chan=" << static_cast<int>(src_chan)
                        << " connects to entry " << entry_fn << " chan=" << static_cast<int>(peer_chan)
                        << ", but entry has no active router on that channel. "
                        << "This would cause the ERISC handshake to hang at STARTED.";

                    // (C2) Direction kinds must match (both Z or both NESW)
                    EthDir entry_dir_val = control_plane.get_eth_chan_direction(entry_fn, static_cast<int>(peer_chan));
                    EXPECT_TRUE(eth_dirs_match_kind(src_dir, entry_dir_val))
                        << "Router direction mismatch: exit " << exit_fn << " chan=" << static_cast<int>(src_chan)
                        << " dir=" << eth_chan_dir_cstr(src_dir) << " -> entry " << entry_fn
                        << " chan=" << static_cast<int>(peer_chan) << " dir=" << eth_chan_dir_cstr(entry_dir_val);
                }
                EXPECT_TRUE(exit_has_channel_to_entry)
                    << "Exit " << exit_fn << " has no active channel connecting to entry " << entry_fn
                    << " (inter-mesh pair M" << *src_mesh << " -> M" << *dst_mesh << ")";
            }
        }
    }

    // (D) Physical cable verification: for every inter-mesh (exit, entry) pair with
    //     an active router channel, verify that the PSD confirms a direct ethernet
    //     connection from that specific exit ASIC channel to the entry ASIC. After the
    //     intermesh_chan_to_peer_ redesign, get_connected_mesh_chip_chan_ids returns the
    //     PHYSICAL peer channel for inter-mesh links (sourced from PSD), so we now also
    //     check the (src_chan, peer_chan) pair exactly matches a PSD cable. This is the
    //     core check that catches the multi-peer cabling bug (e.g. M19D2 -> {M18D3,
    //     M18D5}) that motivated the redesign: a chip with multiple distinct peer ASICs
    //     in the same dest mesh used to silently collapse to connected_chip_ids[0].
    for (std::size_t i = 0; i < num_meshes; i++) {
        for (std::size_t j = 0; j < num_meshes; j++) {
            if (i == j) {
                continue;
            }
            MeshId src_mesh = mesh_ids[i];
            MeshId dst_mesh = mesh_ids[j];
            auto pairs = control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src_mesh, dst_mesh);
            for (const auto& [exit_fn, entry_fn] : pairs) {
                auto exit_asic = topology_mapper.get_asic_id_from_fabric_node_id(exit_fn);
                auto entry_asic = topology_mapper.get_asic_id_from_fabric_node_id(entry_fn);
                auto eth_conns = psd.get_eth_connections(exit_asic, entry_asic);

                for (const auto& [src_chan, src_dir] : control_plane.get_active_fabric_eth_channels(exit_fn)) {
                    auto [peer_fn, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(exit_fn, src_chan);
                    if (peer_fn != entry_fn) {
                        continue;
                    }

                    // src_chan on exit ASIC must have a physical cable to entry ASIC
                    bool psd_has_cable_from_src_chan = false;
                    bool psd_has_exact_pair = false;
                    for (const auto& conn : eth_conns) {
                        if (conn.src_chan == src_chan) {
                            psd_has_cable_from_src_chan = true;
                            if (conn.dst_chan == peer_chan) {
                                psd_has_exact_pair = true;
                                break;
                            }
                        }
                    }
                    EXPECT_TRUE(psd_has_cable_from_src_chan)
                        << "Physical cable mismatch: exit " << exit_fn << " chan=" << static_cast<int>(src_chan)
                        << " has a router that routes toward entry " << entry_fn
                        << ", but PSD has no ethernet cable from ASIC " << exit_asic
                        << " chan=" << static_cast<int>(src_chan) << " to ASIC " << entry_asic << " (PSD has "
                        << eth_conns.size() << " cables between these ASICs)"
                        << ". The reconciliation likely mapped this port to a channel that physically "
                        << "connects to a different ASIC (stolen Z port_id bug).";
                    EXPECT_TRUE(psd_has_exact_pair)
                        << "Per-cable channel mismatch: exit " << exit_fn << " chan=" << static_cast<int>(src_chan)
                        << " -> entry " << entry_fn << " chan=" << static_cast<int>(peer_chan)
                        << ", but PSD has no cable matching this exact (src_chan, dst_chan) pair "
                        << "between ASICs " << exit_asic << " and " << entry_asic
                        << ". intermesh_chan_to_peer_ disagrees with PSD on the physical cable identity.";
                }
            }
        }
    }

    // (F) Reverse-lookup symmetry for inter-mesh hops: get_connected_mesh_chip_chan_ids
    //     must round-trip. If exit_fn:src_chan -> entry_fn:peer_chan, then querying
    //     entry_fn:peer_chan must return exit_fn:src_chan. The redesign places this
    //     invariant in intermesh_chan_to_peer_ which is populated symmetrically for
    //     both endpoints of each PSD cable; an asymmetric entry indicates that the
    //     clear-and-rebuild in convert_port_descriptors_to_intermesh_connections lost
    //     one side of a cable.
    for (std::size_t i = 0; i < num_meshes; i++) {
        for (std::size_t j = 0; j < num_meshes; j++) {
            if (i == j) {
                continue;
            }
            MeshId src_mesh = mesh_ids[i];
            MeshId dst_mesh = mesh_ids[j];
            auto pairs = control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src_mesh, dst_mesh);
            for (const auto& [exit_fn, entry_fn] : pairs) {
                for (const auto& [src_chan, src_dir] : control_plane.get_active_fabric_eth_channels(exit_fn)) {
                    auto [peer_fn, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(exit_fn, src_chan);
                    if (peer_fn != entry_fn) {
                        continue;
                    }
                    auto [reverse_fn, reverse_chan] =
                        control_plane.get_connected_mesh_chip_chan_ids(peer_fn, peer_chan);
                    EXPECT_EQ(reverse_fn, exit_fn) << "Inter-mesh reverse-lookup peer mismatch: " << exit_fn
                                                   << " chan=" << static_cast<int>(src_chan) << " -> " << peer_fn
                                                   << " chan=" << static_cast<int>(peer_chan) << " but reverse returns "
                                                   << reverse_fn << " chan=" << static_cast<int>(reverse_chan)
                                                   << ". intermesh_chan_to_peer_ entries are not symmetric.";
                    EXPECT_EQ(reverse_chan, src_chan)
                        << "Inter-mesh reverse-lookup channel mismatch: " << exit_fn
                        << " chan=" << static_cast<int>(src_chan) << " -> " << peer_fn
                        << " chan=" << static_cast<int>(peer_chan) << " but reverse returns " << reverse_fn
                        << " chan=" << static_cast<int>(reverse_chan)
                        << ". A PSD cable should round-trip through intermesh_chan_to_peer_.";
                }
            }
        }
    }

    // (G) No double-claim of physical (ASIC, chan) endpoints across inter-mesh routes:
    //     Each side of a PSD cable is a single physical resource. If two distinct
    //     logical (exit_fn, peer_fn) attributions both resolve the SAME (asic, chan)
    //     to different peers, that physical channel has been double-booked and one
    //     of the routes will silently misroute. We iterate every exit chip exactly
    //     once and walk its active channels; for each inter-mesh channel we record
    //     the resolved peer keyed by physical (asic, chan). The first sighting
    //     defines the owner; later sightings must agree.
    {
        std::map<std::pair<tt::tt_metal::AsicID, chan_id_t>, std::pair<FabricNodeId, chan_id_t>> exit_chan_owner;
        std::map<std::pair<tt::tt_metal::AsicID, chan_id_t>, std::pair<FabricNodeId, chan_id_t>> entry_chan_owner;
        for (std::size_t i = 0; i < num_meshes; i++) {
            MeshId src_mesh = mesh_ids[i];
            auto coord_range = mesh_graph.get_coord_range(src_mesh);
            for (const auto& src_coord : coord_range) {
                FabricNodeId exit_fn(src_mesh, mesh_graph.coordinate_to_chip(src_mesh, src_coord));
                auto exit_asic = topology_mapper.get_asic_id_from_fabric_node_id(exit_fn);
                for (const auto& [src_chan, src_dir] : control_plane.get_active_fabric_eth_channels(exit_fn)) {
                    auto [peer_fn, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(exit_fn, src_chan);
                    if (peer_fn.mesh_id == src_mesh) {
                        continue;  // intra-mesh, not relevant here
                    }
                    auto peer_asic = topology_mapper.get_asic_id_from_fabric_node_id(peer_fn);
                    auto exit_key = std::make_pair(exit_asic, src_chan);
                    auto entry_key = std::make_pair(peer_asic, peer_chan);
                    auto exit_value = std::make_pair(peer_fn, peer_chan);
                    auto entry_value = std::make_pair(exit_fn, src_chan);

                    auto [exit_it, exit_inserted] = exit_chan_owner.try_emplace(exit_key, exit_value);
                    if (!exit_inserted) {
                        EXPECT_EQ(exit_it->second, exit_value)
                            << "Double-claimed exit channel: ASIC " << exit_asic
                            << " chan=" << static_cast<int>(src_chan) << " on " << exit_fn << " resolves to peer "
                            << peer_fn << " chan=" << static_cast<int>(peer_chan)
                            << " but was previously bound to peer " << exit_it->second.first
                            << " chan=" << static_cast<int>(exit_it->second.second)
                            << ". intermesh_chan_to_peer_ has inconsistent entries for this physical channel.";
                    }
                    auto [entry_it, entry_inserted] = entry_chan_owner.try_emplace(entry_key, entry_value);
                    if (!entry_inserted) {
                        EXPECT_EQ(entry_it->second, entry_value)
                            << "Double-claimed entry channel: ASIC " << peer_asic
                            << " chan=" << static_cast<int>(peer_chan) << " on " << peer_fn << " is the peer of "
                            << exit_fn << " chan=" << static_cast<int>(src_chan) << " but was previously claimed by "
                            << entry_it->second.first << " chan=" << static_cast<int>(entry_it->second.second)
                            << ". A physical channel can only terminate one inter-mesh route.";
                    }
                }
            }
        }
    }

    // (H) Multi-peer cabling explicit coverage: this is the exact scenario that
    //     motivated the connection_hash + intermesh_chan_to_peer_ redesign. Find
    //     every (exit_fn, dst_mesh) where PSD shows cables to >= 2 distinct peer
    //     ASICs in dst_mesh, and verify that:
    //       - the control plane reports >= 2 distinct (exit_fn, entry_fn) pairs
    //       - per-channel routing distributes to all peer ASICs (no silent
    //         collapse to a single connected_chip_ids[0])
    //       - each per-channel hop's (src_chan, peer_chan) matches a PSD cable
    //         to the SAME peer ASIC the routing reports.
    {
        for (std::size_t i = 0; i < num_meshes; i++) {
            MeshId src_mesh = mesh_ids[i];
            auto coord_range_src = mesh_graph.get_coord_range(src_mesh);
            for (const auto& src_coord : coord_range_src) {
                FabricNodeId exit_fn(src_mesh, mesh_graph.coordinate_to_chip(src_mesh, src_coord));
                auto exit_asic = topology_mapper.get_asic_id_from_fabric_node_id(exit_fn);
                for (std::size_t j = 0; j < num_meshes; j++) {
                    if (i == j) {
                        continue;
                    }
                    MeshId dst_mesh = mesh_ids[j];
                    // Only enforce multi-peer representation for mesh pairs that are LOGICALLY
                    // connected in the mesh graph (MGD). Physical cabling can incidentally link
                    // logically-unconnected meshes (e.g. ring stages laid out on physically
                    // adjacent boards); the control plane correctly does not route those, so they
                    // must not be asserted here.
                    {
                        const auto& inter_mesh_connectivity = mesh_graph.get_inter_mesh_connectivity();
                        bool logically_connected = false;
                        if (static_cast<std::size_t>(*src_mesh) < inter_mesh_connectivity.size()) {
                            for (const auto& chip_connections : inter_mesh_connectivity[*src_mesh]) {
                                if (chip_connections.contains(dst_mesh)) {
                                    logically_connected = true;
                                    break;
                                }
                            }
                        }
                        if (!logically_connected) {
                            continue;  // incidental physical cabling, not a logical hop
                        }
                    }
                    // Enumerate distinct peer ASICs in dst_mesh that are physically
                    // cabled to exit_fn per PSD.
                    std::set<tt::tt_metal::AsicID> psd_peer_asics;
                    auto coord_range_dst = mesh_graph.get_coord_range(dst_mesh);
                    for (const auto& dst_coord : coord_range_dst) {
                        FabricNodeId candidate(dst_mesh, mesh_graph.coordinate_to_chip(dst_mesh, dst_coord));
                        auto candidate_asic = topology_mapper.get_asic_id_from_fabric_node_id(candidate);
                        if (!psd.get_eth_connections(exit_asic, candidate_asic).empty()) {
                            psd_peer_asics.insert(candidate_asic);
                        }
                    }
                    if (psd_peer_asics.size() < 2) {
                        continue;  // not a multi-peer chip for this dst_mesh
                    }

                    auto pairs =
                        control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src_mesh, dst_mesh);
                    std::set<tt::tt_metal::AsicID> control_plane_peer_asics_for_exit;
                    for (const auto& [p_exit, p_entry] : pairs) {
                        if (p_exit != exit_fn) {
                            continue;
                        }
                        control_plane_peer_asics_for_exit.insert(
                            topology_mapper.get_asic_id_from_fabric_node_id(p_entry));
                    }
                    EXPECT_EQ(control_plane_peer_asics_for_exit, psd_peer_asics)
                        << "Multi-peer cabling not fully represented in control plane: exit " << exit_fn
                        << " has PSD cables to " << psd_peer_asics.size() << " distinct ASICs in M" << *dst_mesh
                        << ", but control plane only knows about " << control_plane_peer_asics_for_exit.size()
                        << " of them. The lossy connected_chip_ids[0] fallback may have collapsed peers.";

                    // Per-channel routing must distribute across all PSD peers and
                    // each (src_chan, peer_chan) must match a PSD cable to the
                    // reported peer ASIC.
                    std::set<tt::tt_metal::AsicID> peer_asics_via_routing;
                    for (const auto& [src_chan, src_dir] : control_plane.get_active_fabric_eth_channels(exit_fn)) {
                        auto [peer_fn, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(exit_fn, src_chan);
                        if (peer_fn.mesh_id != dst_mesh) {
                            continue;
                        }
                        auto routed_peer_asic = topology_mapper.get_asic_id_from_fabric_node_id(peer_fn);
                        peer_asics_via_routing.insert(routed_peer_asic);
                        bool psd_confirms = false;
                        for (const auto& conn : psd.get_eth_connections(exit_asic, routed_peer_asic)) {
                            if (conn.src_chan == src_chan && conn.dst_chan == peer_chan) {
                                psd_confirms = true;
                                break;
                            }
                        }
                        EXPECT_TRUE(psd_confirms)
                            << "Multi-peer per-channel routing mismatch: exit " << exit_fn
                            << " chan=" << static_cast<int>(src_chan) << " -> " << peer_fn
                            << " chan=" << static_cast<int>(peer_chan)
                            << " but PSD has no cable matching that exact (src_chan, dst_chan) pair "
                            << "between ASICs " << exit_asic << " and " << routed_peer_asic
                            << ". A different peer ASIC may have stolen this channel.";
                    }
                    EXPECT_EQ(peer_asics_via_routing, psd_peer_asics)
                        << "Per-channel routing does not cover all PSD peer ASICs for exit " << exit_fn << " in M"
                        << *dst_mesh << " (routing reaches " << peer_asics_via_routing.size() << " of "
                        << psd_peer_asics.size() << " peers). intermesh_chan_to_peer_ may be incomplete.";
                }
            }
        }
    }

    // (I) Routing-table forwarding is ready for every inter-mesh hop. The decode
    //     pipeline ultimately relies on get_forwarding_direction / get_fabric_route
    //     (driven by inter_mesh_routing_tables_ / intra_mesh_routing_tables_) to
    //     push packets across a hop; if the pair is in the control plane but the
    //     routing table is missing the entry, sockets will handshake but packets
    //     will never arrive. Runs on all ranks: forwarding-direction is derived
    //     from mesh_graph and is globally valid; get_fabric_route is local-only
    //     (uses per-chip routing tables on this host) so we gate it on locality.
    {
        auto local_meshes = control_plane.get_local_mesh_id_bindings();
        std::set<MeshId> local_mesh_set(local_meshes.begin(), local_meshes.end());
        for (std::size_t i = 0; i < num_meshes; i++) {
            for (std::size_t j = 0; j < num_meshes; j++) {
                if (i == j) {
                    continue;
                }
                MeshId src_mesh = mesh_ids[i];
                MeshId dst_mesh = mesh_ids[j];
                auto pairs =
                    control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src_mesh, dst_mesh);
                for (const auto& [exit_fn, entry_fn] : pairs) {
                    auto fwd_dir = control_plane.get_forwarding_direction(exit_fn, entry_fn);
                    EXPECT_TRUE(fwd_dir.has_value())
                        << "Routing table has no forwarding direction from " << exit_fn << " (M" << *src_mesh << ") to "
                        << entry_fn << " (M" << *dst_mesh
                        << "). A decode-pipeline socket between these nodes would handshake but never deliver.";

                    // Local src only: validate channels carry an end-to-end route whose
                    // final hop lands on entry_fn.
                    if (!local_mesh_set.contains(exit_fn.mesh_id)) {
                        continue;
                    }
                    auto fwd_chans = control_plane.get_forwarding_eth_chans_to_chip(exit_fn, entry_fn);
                    EXPECT_FALSE(fwd_chans.empty())
                        << "No forwarding eth channels from " << exit_fn << " to " << entry_fn
                        << " despite the control plane listing them as an inter-mesh pair. "
                        << "get_forwarding_eth_chans_to_chip would return empty, socket send would fail.";
                    for (chan_id_t fwd_chan : fwd_chans) {
                        auto route = control_plane.get_fabric_route(exit_fn, entry_fn, fwd_chan);
                        EXPECT_FALSE(route.empty())
                            << "get_fabric_route returned no route: " << exit_fn
                            << " chan=" << static_cast<int>(fwd_chan) << " -> " << entry_fn
                            << ". The forwarding channel is advertised but routing tables cannot resolve an "
                            << "end-to-end path.";
                        if (!route.empty()) {
                            EXPECT_EQ(route.back().first, entry_fn)
                                << "Route from " << exit_fn << " chan=" << static_cast<int>(fwd_chan)
                                << " claims destination " << entry_fn << " but terminates at " << route.back().first
                                << ". Routing table hop sequence is inconsistent.";
                        }
                    }
                }
            }
        }
    }

    // (E) No orphaned inter-mesh routers: every active router channel on an exit node
    //     that connects to a peer in a different mesh must appear in the
    //     intermesh_exit_peer_fabric_node_id_pairs. If an exit node has a router
    //     channel to a remote mesh but the pair isn't tracked, the peer side won't
    //     know about it and may not have a matching router.
    for (std::size_t i = 0; i < num_meshes; i++) {
        MeshId src_mesh = mesh_ids[i];
        auto exit_node_ids = control_plane.get_exit_fabric_node_ids_between_meshes(src_mesh, src_mesh);
        // Get all exit nodes for all neighbor meshes
        std::set<FabricNodeId> all_exit_nodes;
        for (std::size_t j = 0; j < num_meshes; j++) {
            if (i == j) {
                continue;
            }
            MeshId dst_mesh = mesh_ids[j];
            auto pairs = control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src_mesh, dst_mesh);
            for (const auto& [exit_fn, entry_fn] : pairs) {
                all_exit_nodes.insert(exit_fn);
            }
        }

        for (const auto& exit_fn : all_exit_nodes) {
            for (const auto& [src_chan, src_dir] : control_plane.get_active_fabric_eth_channels(exit_fn)) {
                auto [peer_fn, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(exit_fn, src_chan);
                if (peer_fn.mesh_id == src_mesh) {
                    continue;  // Intra-mesh, not relevant
                }
                // This inter-mesh channel must be tracked in the pairs
                MeshId peer_mesh = peer_fn.mesh_id;
                auto pairs =
                    control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src_mesh, peer_mesh);
                bool found_in_pairs = false;
                for (const auto& [p_exit, p_entry] : pairs) {
                    if (p_exit == exit_fn && p_entry == peer_fn) {
                        found_in_pairs = true;
                        break;
                    }
                }
                EXPECT_TRUE(found_in_pairs)
                    << "Orphaned inter-mesh router: exit " << exit_fn << " chan=" << static_cast<int>(src_chan)
                    << " connects to " << peer_fn << " (M" << *peer_mesh
                    << "), but this pair is not in intermesh_exit_peer_fabric_node_id_pairs. "
                    << "The peer may not have a matching router.";
            }
        }
    }
}

}  // namespace

TEST_F(ControlPlaneFixture, TestBlitzDecodePipelineBuilder) {
    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();

    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_config_for_active_mgd(), tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();
    auto mesh_ids = mesh_graph.get_mesh_ids();
    std::sort(mesh_ids.begin(), mesh_ids.end());
    const auto num_meshes = mesh_ids.size();

    ASSERT_GE(num_meshes, 2u) << "Pipeline builder requires at least 2 meshes";

    const auto generated_stages = tt::tt_metal::internal::blitz::generate_blitz_decode_pipeline(true);
    std::vector<Sp5BlitzPipelineStage> stages;
    stages.reserve(generated_stages.size());
    for (const auto& s : generated_stages) {
        stages.push_back({s.stage_index, s.entry_node_coord, s.exit_node_coord});
    }
    validate_sp5_blitz_decode_pipeline_stages(control_plane, mesh_graph, mesh_ids, stages);
}

// 4-stage pipeline ring of 2x2 RING+LINE stages on a single galaxy (issue #54650 shape class):
// an MGD may declare RING on a 2-device dimension and everything must still come up —
//  - the ring collapses onto the ordinary mesh edge without duplicating connections,
//  - routing planes are not downgraded: both cables of a pair (the "direct" and the "wrap") serve
//    the same direction as extra planes instead of being split across opposite directions,
//  - the inter-mesh ring closes, including the mesh 3 -> mesh 0 loopback.
TEST_F(ControlPlaneFixture, Test2x2StageRingPipelineOnSingleGalaxy) {
    // Only meaningful with the 4-stage 2x2 pipeline-ring MGD; broad fixture filters (e.g.
    // ControlPlaneFixture.*SingleGalaxy*) also run this against unrelated mocks.
    const char* mgd_path_env = std::getenv("TT_MESH_GRAPH_DESC_PATH");
    if (mgd_path_env == nullptr ||
        std::string_view(mgd_path_env).find("2x2_ring_4stage_ring") == std::string_view::npos) {
        GTEST_SKIP() << "Requires the single_galaxy_2x2_ring_4stage_ring MGD via --mesh-graph-descriptor";
    }

    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();

    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();
    auto mesh_ids = mesh_graph.get_mesh_ids();
    std::sort(mesh_ids.begin(), mesh_ids.end());
    ASSERT_EQ(mesh_ids.size(), 4u);

    const auto local_mesh_ids = control_plane.get_local_mesh_id_bindings();
    auto is_local_mesh = [&](MeshId mesh_id) {
        return std::find(local_mesh_ids.begin(), local_mesh_ids.end(), mesh_id) != local_mesh_ids.end();
    };

    for (const auto& mesh_id : mesh_ids) {
        const auto mesh_shape = mesh_graph.get_mesh_shape(mesh_id);
        ASSERT_EQ(mesh_shape[0], 2u);
        ASSERT_EQ(mesh_shape[1], 2u);

        const auto& connectivity = mesh_graph.get_intra_mesh_connectivity().at(*mesh_id);
        for (ChipId chip_id = 0; chip_id < 4; chip_id++) {
            // Every chip of a 2x2 has exactly its two mesh neighbors; the collapsed ring must not
            // add a duplicate wrap connection or relabel the pair onto one direction.
            ASSERT_EQ(connectivity.at(chip_id).size(), 2u);
            std::set<RoutingDirection> directions;
            for (const auto& [peer_chip_id, edge] : connectivity.at(chip_id)) {
                directions.insert(edge.port_direction);

                // Both physical cables of the pair count as routing planes in this one direction.
                // Plane state only exists for the mesh this rank hosts.
                if (is_local_mesh(mesh_id)) {
                    const FabricNodeId fabric_node_id(mesh_id, chip_id);
                    EXPECT_GE(control_plane.get_num_usable_routing_planes(fabric_node_id, edge.port_direction), 2u)
                        << "mesh " << *mesh_id << " chip " << chip_id << " direction "
                        << enchantum::to_string(edge.port_direction);
                }
            }
            EXPECT_EQ(directions.size(), 2u) << "mesh " << *mesh_id << " chip " << chip_id
                                             << ": the two neighbors must sit in two distinct directions";
        }
    }

    // The inter-stage ring closes: every consecutive pair, including the 3 -> 0 loopback, has at
    // least one realized inter-mesh link.
    for (size_t i = 0; i < mesh_ids.size(); i++) {
        const auto src = mesh_ids[i];
        const auto dst = mesh_ids[(i + 1) % mesh_ids.size()];
        const auto exit_pairs = control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src, dst);
        EXPECT_FALSE(exit_pairs.empty()) << "no inter-mesh link between mesh " << *src << " and mesh " << *dst;
    }
}

// Same 4-stage 2x2 pipeline ring, but every axis is declared LINE in the MGD and the fabric config
// requests FABRIC_2D_TORUS_XY on top. Both planar axes are then config-driven torus axes, so ALL
// N/S/E/W edge ports are reserved for the torus (issue #54650) and the declared inter-mesh
// connections have exactly one direction class left: the ring must come up entirely on Z-direction
// routers (Z pairs only with Z, and a Z label reads identically on both ends of a cable, so the
// deadlock-avoidance setting can never mismatch across it).
TEST_F(ControlPlaneFixture, Test2x2StageRingForcedOntoZByConfigTorus) {
    // Only meaningful with the LINE,LINE 4-stage 2x2 pipeline-ring MGD; guard against broad
    // fixture filters running this with unrelated mocks (where TORUS_XY may not even be valid).
    const char* mgd_path_env = std::getenv("TT_MESH_GRAPH_DESC_PATH");
    if (mgd_path_env == nullptr ||
        std::string_view(mgd_path_env).find("2x2_line_4stage_ring") == std::string_view::npos) {
        GTEST_SKIP() << "Requires the single_galaxy_2x2_line_4stage_ring MGD via --mesh-graph-descriptor";
    }

    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();

    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();

    // The requested config stays latched — nothing rewrites it.
    EXPECT_EQ(control_plane.get_fabric_config(), tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY);

    const auto& mesh_graph = control_plane.get_mesh_graph();
    auto mesh_ids = mesh_graph.get_mesh_ids();
    std::sort(mesh_ids.begin(), mesh_ids.end());
    ASSERT_EQ(mesh_ids.size(), 4u);

    // The ring closes on Z: every consecutive pair (including 3 -> 0) has inter-mesh links, and
    // every inter-mesh-facing ethernet channel on this rank's mesh is a Z-direction router.
    const auto local_mesh_ids = control_plane.get_local_mesh_id_bindings();
    auto is_local_mesh = [&](MeshId mesh_id) {
        return std::find(local_mesh_ids.begin(), local_mesh_ids.end(), mesh_id) != local_mesh_ids.end();
    };
    for (size_t i = 0; i < mesh_ids.size(); i++) {
        const auto src = mesh_ids[i];
        const auto dst = mesh_ids[(i + 1) % mesh_ids.size()];
        const auto exit_pairs = control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(src, dst);
        EXPECT_FALSE(exit_pairs.empty()) << "no inter-mesh link between mesh " << *src << " and mesh " << *dst;
        for (const auto& [exit_node, peer_node] : exit_pairs) {
            if (!is_local_mesh(exit_node.mesh_id)) {
                continue;  // per-channel direction state only exists for the mesh this rank hosts
            }
            const auto intermesh_chans = control_plane.get_intermesh_facing_eth_chans(exit_node);
            EXPECT_FALSE(intermesh_chans.empty());
            for (const auto& chan : intermesh_chans) {
                EXPECT_EQ(control_plane.get_eth_chan_direction(exit_node, chan), eth_chan_directions::Z)
                    << "inter-mesh channel " << +chan << " on " << exit_node << " is not a Z-direction router";
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pure CPU-only unit tests for the inter-mesh hop allocator behind the blitz
// decode pipeline builder (detail::assign_non_colliding_hops). No control plane
// or cluster required -- candidate pairs are synthesized to exercise contention,
// backtracking, and infeasible corner cases. Node identity is all that matters
// to the allocator, so synthetic FabricNodeIds stand in for real chips.
// ---------------------------------------------------------------------------
namespace blitz_assign_tests {

using ::tt::tt_fabric::FabricNodeId;
using ::tt::tt_fabric::MeshId;
using ::tt::tt_metal::experimental::tt_fabric::assign_non_colliding_hops;
using HopPair = std::pair<FabricNodeId, FabricNodeId>;

FabricNodeId node(std::uint32_t mesh, std::uint32_t chip) { return FabricNodeId(MeshId{mesh}, chip); }

// Assert: one pair per hop, each chosen pair came from that hop's candidate list, all nodes distinct.
void expect_valid_assignment(const std::vector<std::vector<HopPair>>& candidates, const std::vector<HopPair>& chosen) {
    ASSERT_EQ(chosen.size(), candidates.size());
    std::set<FabricNodeId> seen;
    for (std::size_t i = 0; i < chosen.size(); i++) {
        const bool from_candidates =
            std::find(candidates[i].begin(), candidates[i].end(), chosen[i]) != candidates[i].end();
        EXPECT_TRUE(from_candidates) << "hop " << i << " chose a pair not in its candidate list";
        EXPECT_TRUE(seen.insert(chosen[i].first).second) << "node reused across hops (hop " << i << " exit)";
        EXPECT_TRUE(seen.insert(chosen[i].second).second) << "node reused across hops (hop " << i << " peer)";
    }
}

// The OLD in-ring-order greedy first-fit, kept only to prove a given input is one the old code failed
// on -- so each contention test documents the exact regression it guards against.
bool greedy_first_fit_succeeds(const std::vector<std::vector<HopPair>>& candidates) {
    std::set<FabricNodeId> used;
    for (const auto& hop : candidates) {
        bool found = false;
        for (const auto& p : hop) {
            if (used.contains(p.first) || used.contains(p.second)) {
                continue;
            }
            used.insert(p.first);
            used.insert(p.second);
            found = true;
            break;
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

TEST(BlitzDecodePipelineAssignment, NoContentionLinear) {
    const std::vector<std::vector<HopPair>> candidates = {
        {{node(0, 0), node(1, 0)}},
        {{node(1, 1), node(2, 0)}},
        {{node(2, 1), node(0, 1)}},
    };
    auto result = assign_non_colliding_hops(candidates);
    ASSERT_TRUE(result.has_value());
    expect_valid_assignment(candidates, *result);
}

TEST(BlitzDecodePipelineAssignment, ResolvesContentionGreedyWouldStrand) {
    // hop1's first candidate steals node(2,0), which hop2's only candidate needs -> in-ring-order
    // greedy strands hop2. A valid assignment exists (hop1 takes its second candidate).
    const std::vector<std::vector<HopPair>> candidates = {
        {{node(0, 0), node(1, 0)}},
        {{node(1, 1), node(2, 0)}, {node(1, 2), node(2, 1)}},
        {{node(2, 0), node(0, 1)}},
    };
    EXPECT_FALSE(greedy_first_fit_succeeds(candidates)) << "input should defeat naive greedy first-fit";
    auto result = assign_non_colliding_hops(candidates);
    ASSERT_TRUE(result.has_value());
    expect_valid_assignment(candidates, *result);
}

TEST(BlitzDecodePipelineAssignment, RequiresBacktracking) {
    // hop0's first candidate (A,B) consumes both nodes that hop2's two candidates need, so the solver
    // must undo hop0's first choice and take (C,D). (hop1 is most-constrained, visited first by MRV.)
    const FabricNodeId A = node(0, 0), B = node(1, 0), C = node(0, 1), D = node(1, 1);
    const FabricNodeId E = node(2, 0), F = node(2, 1), G = node(3, 0), H = node(3, 1);
    const std::vector<std::vector<HopPair>> candidates = {
        {{A, B}, {C, D}},
        {{E, F}},
        {{A, G}, {B, H}},
    };
    EXPECT_FALSE(greedy_first_fit_succeeds(candidates)) << "input should require backtracking";
    auto result = assign_non_colliding_hops(candidates);
    ASSERT_TRUE(result.has_value());
    expect_valid_assignment(candidates, *result);
    EXPECT_EQ((*result)[0], (HopPair{C, D})) << "hop0 should be forced onto its second candidate";
}

TEST(BlitzDecodePipelineAssignment, InfeasibleNodeReuse) {
    // Both hops can only use node(0,0) -> no collision-free assignment.
    const std::vector<std::vector<HopPair>> candidates = {
        {{node(0, 0), node(1, 0)}},
        {{node(0, 0), node(2, 0)}},
    };
    EXPECT_FALSE(assign_non_colliding_hops(candidates).has_value());
}

TEST(BlitzDecodePipelineAssignment, InfeasibleEmptyHop) {
    const std::vector<std::vector<HopPair>> candidates = {
        {{node(0, 0), node(1, 0)}},
        {},  // no inter-mesh cable available for this hop
    };
    EXPECT_FALSE(assign_non_colliding_hops(candidates).has_value());
}

TEST(BlitzDecodePipelineAssignment, ResolvesEvenRingContention) {
    // Ring of N meshes, 2 chips each, 2 candidate cables per boundary (a->a, b->b). Adjacent hops share
    // a mesh, so a valid layout must strictly alternate a,b around the ring -- solvable for even N.
    // Simulates the tight decode ring where naive ordering strands a mid-chain hop.
    const std::uint32_t N = 8;
    std::vector<std::vector<HopPair>> candidates(N);
    for (std::uint32_t i = 0; i < N; i++) {
        const std::uint32_t next = (i + 1) % N;
        candidates[i] = {{node(i, 0), node(next, 0)}, {node(i, 1), node(next, 1)}};
    }
    auto result = assign_non_colliding_hops(candidates);
    ASSERT_TRUE(result.has_value());
    expect_valid_assignment(candidates, *result);
}

TEST(BlitzDecodePipelineAssignment, InfeasibleOddRingTwoCables) {
    // Same structure with odd N: strict a/b alternation cannot close the ring -> genuinely infeasible.
    const std::uint32_t N = 3;
    std::vector<std::vector<HopPair>> candidates(N);
    for (std::uint32_t i = 0; i < N; i++) {
        const std::uint32_t next = (i + 1) % N;
        candidates[i] = {{node(i, 0), node(next, 0)}, {node(i, 1), node(next, 1)}};
    }
    EXPECT_FALSE(assign_non_colliding_hops(candidates).has_value());
}

}  // namespace blitz_assign_tests

namespace {
// Build the generated intra-mesh routing table from an express descriptor, letting TopologyMapper solve
// the placement against the discovered PSD -- the same stack the other RoutingTableGenerator tests
// use, so the logical mesh must actually be placeable on the hardware present.
// The mesh graph is returned via out-param to keep it alive for the caller.
std::vector<std::vector<std::vector<tt::tt_fabric::RoutingDirection>>> build_intra_table(
    const std::string& desc_rel_path, std::unique_ptr<tt::tt_fabric::MeshGraph>& mesh_graph_out) {
    auto& metal = tt::tt_metal::MetalContext::instance();
    const auto desc_path = std::filesystem::path(metal.rtoptions().get_root_dir()) / desc_rel_path;
    const auto& cluster = metal.get_cluster();
    mesh_graph_out = std::make_unique<tt::tt_fabric::MeshGraph>(cluster, desc_path.string());
    const auto& dctx = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
    auto psd = tt::tt_metal::run_physical_system_discovery(
        *cluster.get_cluster_desc(), dctx, metal.rtoptions().get_target_device());
    const tt::tt_fabric::MeshId bound_mesh_id = tt::tt_fabric::MeshId{0};
    const tt::tt_fabric::MeshHostRankId bound_host_rank = tt::tt_fabric::MeshHostRankId{0};
    tt::tt_fabric::TopologyMapper topology_mapper(cluster, *dctx, *mesh_graph_out, psd, bound_mesh_id, bound_host_rank);
    tt::tt_fabric::RoutingTableGenerator rtg(topology_mapper);
    return rtg.get_intra_mesh_table();
}

// Walk the memoryless intra-mesh table for every pair of chips on one express-axis line (same column
// on a dim-0 express mesh, same row on a dim-1 one) and assert the deadlock-free invariants of the
// generated table:
//   * every route reaches its destination in bounded hops (loop-free / memoryless-consistent),
//   * a leaf is never an intermediate toward a destination outside its own skipped run,
//   * it uses at most ONE ring crossover, and a crossing into the continuing family is terminal.
// `axis_len` is the express axis's length and `lane_count` the other axis's. Consumes only the
// generated table + mesh graph -> no hardware.
struct SpineHopStats {
    std::size_t route_count = 0;
    std::size_t total_hops = 0;
    int max_hops = 0;
    std::vector<std::size_t> histogram;

    double average_hops() const {
        return route_count == 0 ? 0.0 : static_cast<double>(total_hops) / static_cast<double>(route_count);
    }
};

std::string format_hop_histogram(const SpineHopStats& stats) {
    std::string histogram;
    for (std::size_t hops = 0; hops < stats.histogram.size(); ++hops) {
        if (stats.histogram[hops] == 0) {
            continue;
        }
        histogram += fmt::format("{}{}:{}", histogram.empty() ? "" : ", ", hops, stats.histogram[hops]);
    }
    return histogram;
}

void log_hop_stats(const std::string& topology, const SpineHopStats& stats) {
    log_info(
        tt::LogTest,
        "Route hops for {} (ordered non-self pairs): routes={}, average={:.6f}, max={}, histogram={{{}}}",
        topology,
        stats.route_count,
        stats.average_hops(),
        stats.max_hops,
        format_hop_histogram(stats));
}

// Walk a generated routing table without assuming an express-ring policy. This provides a common
// functionality and hop-count measurement for base meshes and arbitrary future express patterns.
void measure_axis_hops(
    const tt::tt_fabric::MeshGraph& mesh_graph,
    const std::vector<std::vector<std::vector<tt::tt_fabric::RoutingDirection>>>& intra,
    int axis,
    int axis_len,
    int lane_count,
    SpineHopStats* hop_stats) {
    using D = tt::tt_fabric::RoutingDirection;
    const auto& conn = mesh_graph.get_intra_mesh_connectivity()[0];
    ASSERT_TRUE(axis == 0 || axis == 1);
    ASSERT_NE(hop_stats, nullptr);
    *hop_stats = {};

    const auto chip_at = [&](int pos, int lane) {
        return axis == 0 ? pos * lane_count + lane : lane * axis_len + pos;
    };
    const auto step = [&](int chip, D dir) -> int {
        for (const auto& [neighbor, edge] : conn[chip]) {
            if (edge.port_direction == dir) {
                return static_cast<int>(neighbor);
            }
        }
        return -1;
    };

    for (int lane = 0; lane < lane_count; ++lane) {
        for (int src_pos = 0; src_pos < axis_len; ++src_pos) {
            for (int dst_pos = 0; dst_pos < axis_len; ++dst_pos) {
                if (src_pos == dst_pos) {
                    continue;
                }
                const int src = chip_at(src_pos, lane);
                const int dst = chip_at(dst_pos, lane);
                int cur = src;
                int hops = 0;
                while (cur != dst) {
                    const int next = step(cur, intra[0][cur][dst]);
                    ASSERT_GE(next, 0) << "no next hop on axis route " << src << "->" << dst << " at chip " << cur;
                    cur = next;
                    ASSERT_LE(++hops, axis_len + 4) << "routing loop on axis route " << src << "->" << dst;
                }
                if (lane == 0) {
                    ++hop_stats->route_count;
                    hop_stats->total_hops += hops;
                    hop_stats->max_hops = std::max(hop_stats->max_hops, hops);
                    if (hop_stats->histogram.size() <= static_cast<std::size_t>(hops)) {
                        hop_stats->histogram.resize(hops + 1, 0);
                    }
                    ++hop_stats->histogram[hops];
                }
            }
        }
    }
}

void assert_spine_deadlock_free(
    const tt::tt_fabric::MeshGraph& mesh_graph,
    const std::vector<std::vector<std::vector<tt::tt_fabric::RoutingDirection>>>& intra,
    int axis_len,
    int lane_count,
    SpineHopStats* hop_stats = nullptr) {
    using D = tt::tt_fabric::RoutingDirection;
    const tt::tt_fabric::MeshId mesh{0};
    const auto& conn = mesh_graph.get_intra_mesh_connectivity()[0];

    const auto rings = tt::tt_fabric::derive_express_ring_topology(mesh_graph, mesh);
    ASSERT_TRUE(rings.has_value()) << "descriptor declares no express links";
    const int axis = rings->axis_dim;
    ASSERT_TRUE(axis == 0 || axis == 1);
    ASSERT_EQ(rings->axis_len, axis_len);
    // chip = row * width + col, where the express axis is rows (dim 0) or columns (dim 1).
    const auto chip_at = [&](int pos, int lane) {
        if (axis == 0) {
            return pos * lane_count + lane;
        }
        return lane * axis_len + pos;
    };
    const auto on_axis = [&](D dir) {
        if (dir == D::Z) {
            return true;
        }
        if (axis == 0) {
            return dir == D::N || dir == D::S;
        }
        return dir == D::E || dir == D::W;
    };
    const auto row_of = [&](int chip) { return static_cast<int>(mesh_graph.chip_to_coordinate(mesh, chip)[axis]); };
    const auto step = [&](int c, D dir) -> int {
        for (const auto& [v, edge] : conn[c]) {
            if (edge.port_direction == dir) {
                return static_cast<int>(v);
            }
        }
        return -1;
    };

    for (int lane = 0; lane < lane_count; ++lane) {
        for (int rs = 0; rs < axis_len; ++rs) {
            for (int rd = 0; rd < axis_len; ++rd) {
                if (rs == rd) {
                    continue;
                }
                const int src = chip_at(rs, lane);
                const int dst = chip_at(rd, lane);
                int cur = src, crossovers = 0, hops = 0;
                while (cur != dst) {
                    const D dir = intra[0][cur][dst];
                    ASSERT_TRUE(on_axis(dir))
                        << "non-axis dir on spine route " << src << "->" << dst << " at chip " << cur;
                    const int nxt = step(cur, dir);
                    ASSERT_GE(nxt, 0) << "no neighbor for dir at chip " << cur;
                    const int cur_row = row_of(cur);
                    const int nxt_row = row_of(nxt);
                    // The table must be the ring policy, not merely compatible with it.
                    EXPECT_EQ(nxt_row, rings->next_row(cur_row, rd))
                        << "table hop at chip " << cur << " toward " << dst << " disagrees with the ring policy";
                    // A leaf may be passed through only while egressing the source's own run or
                    // ingressing the destination's; a leaf in neither run is a real detour.
                    if (cur != src && rings->is_leaf(cur_row)) {
                        const bool own_run = rings->leaf_run_of[cur_row] == rings->leaf_run_of[rs] ||
                                             rings->leaf_run_of[cur_row] == rings->leaf_run_of[rd];
                        EXPECT_TRUE(own_run)
                            << "leaf row " << cur_row << " used as transit on spine route " << src << "->" << dst;
                    }
                    if (!rings->is_leaf(cur_row) && !rings->is_leaf(nxt_row) &&
                        rings->domain_of[cur_row] != rings->domain_of[nxt_row]) {
                        ++crossovers;
                        // Crossing into the continuing family is terminal; the reverse acquires it.
                        if (rings->domain_of[nxt_row] == rings->continue_src_domain) {
                            EXPECT_EQ(nxt, dst) << "non-terminal crossing into the continuing family on spine route "
                                                << src << "->" << dst << " (at chip " << cur << ")";
                        }
                    }
                    cur = nxt;
                    ASSERT_LE(++hops, axis_len + 4) << "routing loop on spine route " << src << "->" << dst;
                }
                EXPECT_LE(crossovers, 1)
                    << "spine route " << src << "->" << dst << " used " << crossovers << " crossovers";
                // Every lane has the same logical 32-chip axis. Collect one lane so route_count is
                // the intuitive N*(N-1) ordered non-self pairs rather than that value times lane_count.
                if (hop_stats != nullptr && lane == 0) {
                    ++hop_stats->route_count;
                    hop_stats->total_hops += hops;
                    hop_stats->max_hops = std::max(hop_stats->max_hops, hops);
                    if (hop_stats->histogram.size() <= static_cast<std::size_t>(hops)) {
                        hop_stats->histogram.resize(hops + 1, 0);
                    }
                    ++hop_stats->histogram[hops];
                }
            }
        }
    }
}
}  // namespace

// 8x4 single-family spine routing, using a Galaxy or mock cluster.
TEST(ExpressLinkRoutingTest, IntraMesh8x4DeadlockFree) {
    if (!express_link_cluster_available()) {
        GTEST_SKIP() << kNoClusterSkipMsg;
    }
    std::unique_ptr<tt::tt_fabric::MeshGraph> mg;
    const auto intra = build_intra_table(
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_8x4_mesh_graph_descriptor.textproto", mg);
    ASSERT_EQ(intra.size(), 1u);
    ASSERT_EQ(intra[0].size(), 32u);
    const auto& table = intra[0];
    using D = RoutingDirection;
    EXPECT_EQ(table[8][20], D::Z);
    EXPECT_EQ(table[20][8], D::Z);
    EXPECT_EQ(table[4][24], D::S);
    EXPECT_EQ(table[8][24], D::Z);
    EXPECT_EQ(table[8][16], D::Z);
    EXPECT_EQ(table[0][1], D::E);
    EXPECT_EQ(table[8][8], D::C);
    assert_spine_deadlock_free(*mg, intra, /*axis_len=*/8, /*lane_count=*/4);
}

// 16x4 LINE axis with ex4 and ex8 fused into one protected family.
TEST(ExpressLinkRoutingTest, IntraMesh16x4MergedFamiliesDeadlockFree) {
    if (!express_link_cluster_available()) {
        GTEST_SKIP() << kNoClusterSkipMsg;
    }
    if (world_size() != 2) {
        GTEST_SKIP() << "express_links_16x4 declares 2 host ranks; run under tt-run with 2 ranks";
    }
    std::unique_ptr<tt::tt_fabric::MeshGraph> mg;
    const auto intra = build_intra_table(
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_16x4_mesh_graph_descriptor.textproto", mg);
    ASSERT_EQ(intra.size(), 1u);
    ASSERT_EQ(intra[0].size(), 64u);
    assert_spine_deadlock_free(*mg, intra, /*axis_len=*/16, /*lane_count=*/4);
}

// 32x4 two-family spine routing with at most one crossover.
TEST(ExpressLinkRoutingTest, IntraMesh32x4DeadlockFree) {
    if (!express_link_cluster_available()) {
        GTEST_SKIP() << kNoClusterSkipMsg;
    }
    if (world_size() != 4) {
        GTEST_SKIP() << "express_links_32x4 declares 4 host ranks; run under tt-run with 4 ranks";
    }
    std::unique_ptr<tt::tt_fabric::MeshGraph> mg;
    const auto intra = build_intra_table(
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_32x4_mesh_graph_descriptor.textproto", mg);
    ASSERT_EQ(intra.size(), 1u);
    ASSERT_EQ(intra[0].size(), 128u);

    using D = tt::tt_fabric::RoutingDirection;
    const auto& t = intra[0];
    // Column 0, chip = row*4. Only unique-shortest-safe routes are spot-checked (tie cases are left
    // to the whole-spine safety walk below). ex8 chord rows 0<->7, ex4 chord rows 2<->5.
    EXPECT_EQ(t[0][28], D::Z);  // row0->row7 : ex8 chord (the chord itself)
    EXPECT_EQ(t[0][32], D::Z);  // row0->row8 : ex8 chord then connector
    EXPECT_EQ(t[0][60], D::Z);  // row0->row15: ride ex8 (chord,conn,chord)
    EXPECT_EQ(t[8][36], D::Z);  // row2->row9 : ex4 chord (rows 2<->5)
    EXPECT_EQ(t[0][4], D::S);   // row0->row1 : adjacent base
    EXPECT_EQ(t[0][8], D::S);   // row0(ex8)->row2(ex4): single crossover, base S first
    EXPECT_EQ(t[0][0], D::C);   // self

    SpineHopStats hop_stats;
    assert_spine_deadlock_free(*mg, intra, /*axis_len=*/32, /*lane_count=*/4, &hop_stats);
    ASSERT_EQ(hop_stats.route_count, 32u * 31u);

    log_hop_stats("ex4+ex8 express mesh, one 32-chip axis", hop_stats);
}

TEST(ExpressLinkRoutingTest, CompareBaseAndExpress32ChipAxisHopStats) {
    if (!express_link_cluster_available()) {
        GTEST_SKIP() << kNoClusterSkipMsg;
    }
    if (world_size() != 4) {
        GTEST_SKIP() << "32x4 comparison declares 4 host ranks; run under tt-run with 4 ranks";
    }

    std::unique_ptr<tt::tt_fabric::MeshGraph> base_mesh;
    const auto base_intra = build_intra_table(
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/subtorus/subtorus_32x4_mesh_graph_descriptor.textproto",
        base_mesh);
    ASSERT_EQ(base_intra.size(), 1u);
    ASSERT_EQ(base_intra[0].size(), 128u);
    SpineHopStats base_stats;
    measure_axis_hops(*base_mesh, base_intra, /*axis=*/0, /*axis_len=*/32, /*lane_count=*/4, &base_stats);

    std::unique_ptr<tt::tt_fabric::MeshGraph> express_mesh;
    const auto express_intra = build_intra_table(
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_32x4_mesh_graph_descriptor.textproto",
        express_mesh);
    ASSERT_EQ(express_intra.size(), 1u);
    ASSERT_EQ(express_intra[0].size(), 128u);
    SpineHopStats express_stats;
    measure_axis_hops(
        *express_mesh, express_intra, /*axis=*/0, /*axis_len=*/32, /*lane_count=*/4, &express_stats);

    ASSERT_EQ(base_stats.route_count, 32u * 31u);
    ASSERT_EQ(express_stats.route_count, base_stats.route_count);
    EXPECT_LT(express_stats.average_hops(), base_stats.average_hops());
    log_hop_stats("base sub-torus mesh, one 32-chip axis", base_stats);
    log_hop_stats("ex4+ex8 express mesh, one 32-chip axis", express_stats);
}

TEST(ExpressLinkRoutingTest, IntraMesh4x32ExpressOnDim1) {
    if (!express_link_cluster_available()) {
        GTEST_SKIP() << kNoClusterSkipMsg;
    }
    if (world_size() != 4) {
        GTEST_SKIP() << "express_links_4x32 declares 4 host ranks; run under tt-run with 4 ranks";
    }
    std::unique_ptr<tt::tt_fabric::MeshGraph> mg;
    const auto intra = build_intra_table(
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_4x32_mesh_graph_descriptor.textproto", mg);
    ASSERT_EQ(intra.size(), 1u);
    ASSERT_EQ(intra[0].size(), 128u);

    using D = tt::tt_fabric::RoutingDirection;
    const auto& t = intra[0];
    // chip = row*32 + col. These mirror the 32x4 checks with row and column transposed.
    EXPECT_EQ(t[0][7], D::Z);    // col0->col7: ex8 chord
    EXPECT_EQ(t[0][8], D::Z);    // col0->col8: ex8 chord then connector
    EXPECT_EQ(t[0][15], D::Z);   // col0->col15: ride ex8
    EXPECT_EQ(t[2][9], D::Z);    // col2->col9: ex4 chord
    EXPECT_EQ(t[0][1], D::E);    // adjacent base edge
    EXPECT_EQ(t[0][2], D::E);    // ex8->ex4 crossover starts on the base edge
    EXPECT_EQ(t[0][0], D::C);    // self

    // Dimension order is unchanged: N/S completes before the E/W express phase.
    EXPECT_EQ(t[0][39], D::S);   // (0,0)->(1,7)
    EXPECT_EQ(t[32][39], D::Z);  // then col0->col7 on row 1

    assert_spine_deadlock_free(*mg, intra, /*axis_len=*/32, /*lane_count=*/4);
}

// Verify representative direct hops lower to physical channels.
TEST_F(ControlPlaneFixture, TestExpressPhysicalLowering8x4) {
    if (!express_link_cluster_available()) {
        GTEST_SKIP() << kNoClusterSkipMsg;
    }
    const std::filesystem::path desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_8x4_mesh_graph_descriptor.textproto";

    // RELAXED: bind whatever physical channels exist. FABRIC_2D_TORUS_XY matches the descriptor's
    // [RING, RING], keeping both wraps; a narrower config would strip the row wrap the ring needs.
    auto control_plane = make_control_plane(
        desc_path,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE,
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY);

    using D = tt::tt_fabric::RoutingDirection;
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();

    // physical eth channels on `a` that directly connect a->b
    const auto chans_between = [&](tt::ChipId a, tt::ChipId b) {
        std::unordered_set<chan_id_t> chans;
        for (const auto& pair :
             cluster.get_cluster_desc()->get_directly_connected_ethernet_channels_between_chips(a, b)) {
            chans.insert(static_cast<chan_id_t>(std::get<0>(pair)));
        }
        return chans;
    };

    struct Hop {
        int src;
        int dst;
        D dir;
    };
    const std::vector<Hop> expected = {
        {8, 20, D::Z},
        {20, 8, D::Z},
        {8, 12, D::S},
        {0, 1, D::E},
        {0, 4, D::S},
        {8, 9, D::E},
    };
    for (const auto& h : expected) {
        tt::tt_fabric::FabricNodeId src{tt::tt_fabric::MeshId{0}, static_cast<std::uint32_t>(h.src)};
        tt::tt_fabric::FabricNodeId dst{tt::tt_fabric::MeshId{0}, static_cast<std::uint32_t>(h.dst)};

        // forwarding direction matches the expected first hop
        auto dir = control_plane->get_forwarding_direction(src, dst);
        EXPECT_TRUE(dir.has_value() && *dir == h.dir)
            << h.src << "->" << h.dst << ": dir=" << (dir.has_value() ? static_cast<int>(*dir) : -1) << " expected "
            << static_cast<int>(h.dir);

        // egress channels exist
        auto fwd = control_plane->get_forwarding_eth_chans_to_chip(src, dst);
        EXPECT_FALSE(fwd.empty()) << "no forwarding eth chans for " << h.src << "->" << h.dst;

        auto phys_src = control_plane->get_physical_chip_id_from_fabric_node_id(src);
        auto phys_dst = control_plane->get_physical_chip_id_from_fabric_node_id(dst);
        auto expected_chans = chans_between(phys_src, phys_dst);
        EXPECT_FALSE(expected_chans.empty()) << h.src << "->" << h.dst << " mapped to physically non-adjacent "
                                             << "chips " << phys_src << "," << phys_dst;
        for (auto c : fwd) {
            EXPECT_TRUE(expected_chans.contains(c))
                << "fwd chan " << static_cast<int>(c) << " for " << h.src << "->" << h.dst
                << " does not physically connect chip " << phys_src << "->" << phys_dst;
        }
    }

    // every chip keeps at least 3 base (N/E/S/W) directions (columns RING, LINE rows drop one of N/S at r0/r7)
    for (int c = 0; c < 32; ++c) {
        tt::tt_fabric::FabricNodeId fn{tt::tt_fabric::MeshId{0}, static_cast<std::uint32_t>(c)};
        int base = 0;
        for (D d : {D::N, D::E, D::S, D::W}) {
            if (!control_plane->get_active_fabric_eth_channels_in_direction(fn, d).empty()) {
                ++base;
            }
        }
        EXPECT_GE(base, 3) << "chip " << c << " has only " << base << " base directions (expected >=3)";
    }
}

// 32x4 multi-rank express lowering: every express-endpoint pair routes via Z, backed by physical Z channels on
// the rank that owns the source chip. Run multi-rank under tt-run with a 4-rank subtorus mock mapping.
TEST_F(ControlPlaneFixture, TestExpressPhysicalLowering32x4) {
    if (!express_link_cluster_available()) {
        GTEST_SKIP() << kNoClusterSkipMsg;
    }
    if (world_size() != 4) {
        GTEST_SKIP() << "express_links_32x4 declares 4 host ranks; run under tt-run with 4 ranks";
    }
    const std::filesystem::path desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_32x4_mesh_graph_descriptor.textproto";

    // FABRIC_2D_TORUS_XY: [RING, RING] keeps both wraps.
    auto control_plane = make_control_plane(
        desc_path,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE,
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY);

    using D = tt::tt_fabric::RoutingDirection;
    // One direct express pair per rank, plus the wrapping span-4 chord.
    const std::vector<std::pair<int, int>> row_blocks = {{0, 7}, {8, 15}, {16, 23}, {24, 31}, {30, 1}};
    int local_sources_checked = 0;
    int remote_sources_skipped = 0;
    for (const auto& [ra, rb] : row_blocks) {
        tt::tt_fabric::FabricNodeId src{tt::tt_fabric::MeshId{0}, static_cast<std::uint32_t>(ra * 4)};
        tt::tt_fabric::FabricNodeId dst{tt::tt_fabric::MeshId{0}, static_cast<std::uint32_t>(rb * 4)};

        auto dir = control_plane->get_forwarding_direction(src, dst);
        EXPECT_TRUE(dir.has_value() && *dir == D::Z) << "express r" << ra << "->r" << rb << " not routed via Z";

        // Local chips must have physical Z channels; remote sources throw on this rank.
        try {
            EXPECT_FALSE(control_plane->get_active_fabric_eth_channels_in_direction(src, D::Z).empty())
                << "no physical Z channels at local chip " << (ra * 4);
            local_sources_checked++;
        } catch (const std::exception&) {
            remote_sources_skipped++;
        }
    }
    EXPECT_GT(local_sources_checked, 0) << remote_sources_skipped << " express sources threw as remote on this rank";
}

// The transpose of TestExpressPhysicalLowering32x4: the chords run along the 32 columns, so every
// express-endpoint column pair on row 0 must route via Z and be backed by physical Z channels on the
// rank that owns the source. This is the check that the 4x32 logical mesh places onto the Galaxy
// with its express axis on the physical long axis.
TEST_F(ControlPlaneFixture, TestExpressPhysicalLowering4x32) {
    if (!express_link_cluster_available()) {
        GTEST_SKIP() << kNoClusterSkipMsg;
    }
    if (world_size() != 4) {
        GTEST_SKIP() << "express_links_4x32 declares 4 host ranks; run under tt-run with 4 ranks";
    }
    const std::filesystem::path desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_4x32_mesh_graph_descriptor.textproto";

    // FABRIC_2D_TORUS_XY: [RING, RING] keeps both wraps.
    auto control_plane = make_control_plane(
        desc_path,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE,
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY);

    using D = tt::tt_fabric::RoutingDirection;
    // One direct express pair per rank, plus the wrapping span-4 chord. chip = row * 32 + col.
    const std::vector<std::pair<int, int>> column_blocks = {{0, 7}, {8, 15}, {16, 23}, {24, 31}, {30, 1}};
    int local_sources_checked = 0;
    int remote_sources_skipped = 0;
    for (const auto& [ca, cb] : column_blocks) {
        tt::tt_fabric::FabricNodeId src{tt::tt_fabric::MeshId{0}, static_cast<std::uint32_t>(ca)};
        tt::tt_fabric::FabricNodeId dst{tt::tt_fabric::MeshId{0}, static_cast<std::uint32_t>(cb)};

        auto dir = control_plane->get_forwarding_direction(src, dst);
        EXPECT_TRUE(dir.has_value() && *dir == D::Z) << "express c" << ca << "->c" << cb << " not routed via Z";

        // Local chips must have physical Z channels; remote sources throw on this rank.
        try {
            EXPECT_FALSE(control_plane->get_active_fabric_eth_channels_in_direction(src, D::Z).empty())
                << "no physical Z channels at local chip " << ca;
            local_sources_checked++;
        } catch (const std::exception&) {
            remote_sources_skipped++;
        }
    }
    EXPECT_GT(local_sources_checked, 0) << remote_sources_skipped << " express sources threw as remote on this rank";
}

}  // namespace tt::tt_fabric::fabric_router_tests
