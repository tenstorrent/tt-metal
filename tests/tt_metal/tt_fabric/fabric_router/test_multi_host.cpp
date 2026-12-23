// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include "tt_metal/fabric/topology_mapper.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <tt_stl/span.hpp>
#include <cstring>
#include <unistd.h>

#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include "impl/context/metal_context.hpp"
#include "tt_metal/fabric/fabric_host_utils.hpp"
#include "tt_metal/fabric/physical_system_descriptor.hpp"
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <hostdevcommon/fabric_common.h>
#include <tt-logger/tt-logger.hpp>
#include "tests/tt_metal/tt_fabric/common/utils.hpp"
using tt::tt_fabric::fabric_router_tests::check_asic_mapping_against_golden;
using tt::tt_fabric::fabric_router_tests::check_intermesh_port_assignment_against_golden;
using tt::tt_fabric::fabric_router_tests::expect_galaxy_corner_folding_check;
using tt::tt_fabric::fabric_router_tests::expect_mesh_graph_host_topology_matches_runtime;

namespace tt::tt_fabric::multi_host_tests {

std::vector<std::pair<FabricNodeId, FabricNodeId>> get_all_intermesh_connections(const ControlPlane& control_plane) {
    std::vector<std::pair<FabricNodeId, FabricNodeId>> all_intermesh_connections;
    const auto& inter_conn = control_plane.get_mesh_graph().get_inter_mesh_connectivity();
    for (size_t mesh_id_val = 0; mesh_id_val < inter_conn.size(); ++mesh_id_val) {
        const auto& mesh = inter_conn[mesh_id_val];
        for (size_t chip_id = 0; chip_id < mesh.size(); ++chip_id) {
            const auto& connections = mesh[chip_id];
            for (const auto& [dst_mesh_id, edge] : connections) {
                for (auto dst_chip_id : edge.connected_chip_ids) {
                    all_intermesh_connections.push_back(
                        {FabricNodeId(
                             MeshId(static_cast<unsigned int>(mesh_id_val)), static_cast<std::uint32_t>(chip_id)),
                         FabricNodeId(MeshId(*dst_mesh_id), dst_chip_id)});
                }
            }
        }
    }
    return all_intermesh_connections;
}

std::vector<std::pair<FabricNodeId, FabricNodeId>> get_all_intramesh_connections(const ControlPlane& control_plane) {
    std::vector<std::pair<FabricNodeId, FabricNodeId>> all_intramesh_connections;
    const auto& intra_mesh_connectivity = control_plane.get_mesh_graph().get_intra_mesh_connectivity();
    for (size_t mesh_id_val = 0; mesh_id_val < intra_mesh_connectivity.size(); ++mesh_id_val) {
        const auto& mesh = intra_mesh_connectivity[mesh_id_val];
        for (size_t chip_id = 0; chip_id < mesh.size(); ++chip_id) {
            const auto& connections = mesh[chip_id];
            for (const auto& [dst_chip_id, edge] : connections) {
                for (auto dst_chip_id : edge.connected_chip_ids) {
                    all_intramesh_connections.push_back(
                        {FabricNodeId(
                             MeshId(static_cast<unsigned int>(mesh_id_val)), static_cast<std::uint32_t>(chip_id)),
                         FabricNodeId(MeshId(static_cast<unsigned int>(mesh_id_val)), dst_chip_id)});
                }
            }
        }
    }
    return all_intramesh_connections;
}

std::unique_ptr<ControlPlane> make_control_plane(
    const std::filesystem::path& graph_desc,
    FabricConfig fabric_config = FabricConfig::DISABLED,
    FabricReliabilityMode fabric_reliability_mode = FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
    const FabricRouterConfig& fabric_router_config = FabricRouterConfig{}) {
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const auto& distributed_context = tt::tt_metal::MetalContext::instance().full_world_distributed_context();
    auto config = fabric_router_tests::make_control_plane_config(fabric_config, fabric_reliability_mode);
    config.router_config = fabric_router_config;

    if (graph_desc.empty()) {
        return std::make_unique<ControlPlane>(cluster, rtoptions, hal, distributed_context, config);
    }
    return std::make_unique<ControlPlane>(cluster, rtoptions, hal, distributed_context, graph_desc.string(), config);
}

// Deterministic, rank-independent list of requested inter-mesh boundaries. requested_intermesh_connections
// is an unordered_map, so its native iteration order is unsafe to drive a collective (all ranks must walk
// the boundaries in the same order and count); sort into a stable vector first.
std::vector<std::pair<uint32_t, uint32_t>> requested_intermesh_boundaries(const ControlPlane& control_plane) {
    std::vector<std::pair<uint32_t, uint32_t>> boundaries;
    for (const auto& [src_mesh, dst_to_count] : control_plane.get_mesh_graph().get_requested_intermesh_connections()) {
        for (const auto& [dst_mesh, _count] : dst_to_count) {
            boundaries.emplace_back(src_mesh, dst_mesh);
        }
    }
    std::sort(boundaries.begin(), boundaries.end());
    return boundaries;
}

// Cross-rank audit of the resolved inter-mesh exit/peer pairs, via the control-plane placement API
// (get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes). This is COLLECTIVE and MUST be called on
// every rank before any rank-0-only early return. It guards the deadlock-class bugs surfaced by the
// dual_4x16 investigation (see tt_metal/fabric/intermesh_dual_galaxy_asymmetry_findings.md):
//   * Finding A -- num_resolved_between must be identical on every rank. The apply path pushes one exit/peer
//     pair per channel and the cross-host merge dedups only remote contributions, so a boundary whose meshes
//     are split across hosts can resolve e.g. 3 on some ranks and 4 on others -> strict validation throws on
//     a subset of ranks -> MPI deadlock. Here we all-reduce MIN/MAX of each boundary's resolved count and of
//     an order-sensitive content checksum, and require agreement.
//   * Finding E -- the pair list must be deterministically ordered (sorted on the FULL (exit, peer) pair, not
//     just the exit chip), else downstream pipeline generation inherits host-dependent peer assignments.
void expect_intermesh_resolved_pairs_consistent_across_ranks(const ControlPlane& control_plane) {
    using tt::tt_metal::distributed::multihost::ReduceOp;
    const auto& ctx = tt::tt_metal::MetalContext::instance().full_world_distributed_context();
    const int world = static_cast<int>(*ctx.size());

    const auto boundaries = requested_intermesh_boundaries(control_plane);
    if (boundaries.empty()) {
        return;  // nothing requested; the callers separately assert boundaries > 0
    }

    // FNV-1a fold so the checksum is order-sensitive: two ranks with the same pairs in a different order
    // (Finding E) produce different checksums and fail the agreement check below.
    auto fold = [](uint64_t h, uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
        return h;
    };

    std::vector<int64_t> local_count(boundaries.size());
    std::vector<int64_t> local_chan_count(boundaries.size());  // total forwarding eth channels backing the boundary
    std::vector<uint64_t> local_cksum(boundaries.size());
    std::vector<uint64_t> local_chan_cksum(boundaries.size());  // per-connection channel/direction signature
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
        const auto pairs = control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(
            MeshId{boundaries[i].first}, MeshId{boundaries[i].second});
        local_count[i] = static_cast<int64_t>(pairs.size());

        uint64_t cks = 1469598103934665603ull;
        uint64_t chan_cks = 1469598103934665603ull;
        int64_t chan_count = 0;
        for (const auto& pr : pairs) {
            cks = fold(cks, static_cast<uint64_t>(*pr.first.mesh_id));
            cks = fold(cks, static_cast<uint64_t>(pr.first.chip_id));
            cks = fold(cks, static_cast<uint64_t>(*pr.second.mesh_id));
            cks = fold(cks, static_cast<uint64_t>(pr.second.chip_id));

            // Channel-level consistency: it is not enough for the exit/peer CHIP pairs to line up -- the
            // channels backing each connection must line up too. Fold, per connection, the routing-table
            // forwarding direction (channel class) plus the SET of active eth channels the exit node exposes
            // in that direction. Both sources are globally consistent on every rank:
            //   * get_forwarding_direction reads the inter-mesh routing table, built from the rank-0 broadcast
            //     intermesh_connections (identical on every rank);
            //   * get_active_fabric_eth_channels_in_direction reads router_port_directions_to_physical_eth_chan_map_,
            //     which is all-gathered/merged across every host
            //     (collect_and_merge_router_port_directions_from_all_hosts), so each rank holds the same union set for
            //     every node.
            // The eth channels are sorted into an order-independent signature (the merge appends in
            // broadcast-root order, so the raw order is rank-dependent even though the set is not). A
            // divergence means a connection resolved to a different channel/direction on some rank even though
            // the chip pair matched.
            const auto fwd_dir = control_plane.get_forwarding_direction(pr.first, pr.second);
            chan_cks = fold(chan_cks, static_cast<uint64_t>(*pr.first.mesh_id));
            chan_cks = fold(chan_cks, static_cast<uint64_t>(pr.first.chip_id));
            chan_cks = fold(chan_cks, static_cast<uint64_t>(*pr.second.mesh_id));
            chan_cks = fold(chan_cks, static_cast<uint64_t>(pr.second.chip_id));
            chan_cks = fold(chan_cks, fwd_dir.has_value() ? static_cast<uint64_t>(*fwd_dir) : ~0ull);
            if (fwd_dir.has_value()) {
                auto dir_chans = control_plane.get_active_fabric_eth_channels_in_direction(pr.first, *fwd_dir);
                std::sort(dir_chans.begin(), dir_chans.end());
                chan_count += static_cast<int64_t>(dir_chans.size());
                chan_cks = fold(chan_cks, static_cast<uint64_t>(dir_chans.size()));
                for (const auto ch : dir_chans) {
                    chan_cks = fold(chan_cks, static_cast<uint64_t>(ch));
                }
            }
        }
        local_cksum[i] = cks;
        local_chan_cksum[i] = chan_cks;
        local_chan_count[i] = chan_count;

        // Finding E: full-pair ordering must be deterministic (a .first-only sort leaves peer order
        // unspecified for any exit chip that reaches multiple peers).
        EXPECT_TRUE(std::is_sorted(pairs.begin(), pairs.end()))
            << "Inter-mesh exit/peer pairs for M" << boundaries[i].first << "->M" << boundaries[i].second
            << " are not fully (exit,peer)-sorted (Finding E: nondeterministic peer order).";
    }

    if (world <= 1) {
        return;  // cross-rank agreement is only meaningful with multiple ranks
    }

    std::vector<int64_t> count_min(boundaries.size()), count_max(boundaries.size());
    std::vector<int64_t> chan_count_min(boundaries.size()), chan_count_max(boundaries.size());
    std::vector<uint64_t> cksum_min(boundaries.size()), cksum_max(boundaries.size());
    std::vector<uint64_t> chan_cksum_min(boundaries.size()), chan_cksum_max(boundaries.size());
    ctx.all_reduce(
        ttsl::Span<int64_t>(local_count.data(), local_count.size()),
        ttsl::Span<int64_t>(count_min.data(), count_min.size()),
        ReduceOp::MIN);
    ctx.all_reduce(
        ttsl::Span<int64_t>(local_count.data(), local_count.size()),
        ttsl::Span<int64_t>(count_max.data(), count_max.size()),
        ReduceOp::MAX);
    ctx.all_reduce(
        ttsl::Span<int64_t>(local_chan_count.data(), local_chan_count.size()),
        ttsl::Span<int64_t>(chan_count_min.data(), chan_count_min.size()),
        ReduceOp::MIN);
    ctx.all_reduce(
        ttsl::Span<int64_t>(local_chan_count.data(), local_chan_count.size()),
        ttsl::Span<int64_t>(chan_count_max.data(), chan_count_max.size()),
        ReduceOp::MAX);
    ctx.all_reduce(
        ttsl::Span<uint64_t>(local_cksum.data(), local_cksum.size()),
        ttsl::Span<uint64_t>(cksum_min.data(), cksum_min.size()),
        ReduceOp::MIN);
    ctx.all_reduce(
        ttsl::Span<uint64_t>(local_cksum.data(), local_cksum.size()),
        ttsl::Span<uint64_t>(cksum_max.data(), cksum_max.size()),
        ReduceOp::MAX);
    ctx.all_reduce(
        ttsl::Span<uint64_t>(local_chan_cksum.data(), local_chan_cksum.size()),
        ttsl::Span<uint64_t>(chan_cksum_min.data(), chan_cksum_min.size()),
        ReduceOp::MIN);
    ctx.all_reduce(
        ttsl::Span<uint64_t>(local_chan_cksum.data(), local_chan_cksum.size()),
        ttsl::Span<uint64_t>(chan_cksum_max.data(), chan_cksum_max.size()),
        ReduceOp::MAX);

    for (std::size_t i = 0; i < boundaries.size(); ++i) {
        EXPECT_EQ(count_min[i], count_max[i])
            << "Rank-divergent resolved count for boundary M" << boundaries[i].first << "->M" << boundaries[i].second
            << ": ranks disagree (min=" << count_min[i] << ", max=" << count_max[i] << ", this rank=" << local_count[i]
            << "). num_resolved_between must be identical on every rank (Finding A: per-channel duplicate "
               "exit/peer pairs + inconsistent cross-host merge dedup -> subset-of-ranks validation throw -> "
               "MPI deadlock).";
        EXPECT_EQ(cksum_min[i], cksum_max[i])
            << "Rank-divergent resolved exit/peer pair SET for boundary M" << boundaries[i].first << "->M"
            << boundaries[i].second
            << ": the merged pairs differ in content or order across ranks (Finding A/E). The cross-host merge "
               "must be order-independent and every rank must arrive at the same, deterministically ordered set.";
        // Channel-level agreement: the chip pairs matching is not sufficient -- the channels (forwarding
        // direction + forwarding eth channel ids) that actually carry each connection must also line up.
        EXPECT_EQ(chan_count_min[i], chan_count_max[i])
            << "Rank-divergent forwarding-CHANNEL count for boundary M" << boundaries[i].first << "->M"
            << boundaries[i].second << ": ranks disagree (min=" << chan_count_min[i] << ", max=" << chan_count_max[i]
            << ", this rank=" << local_chan_count[i]
            << "). The number of eth channels backing the resolved connections must be identical on every rank; "
               "a mismatch means the channels of the connections do not line up (Finding A at channel "
               "granularity).";
        EXPECT_EQ(chan_cksum_min[i], chan_cksum_max[i])
            << "Rank-divergent forwarding-CHANNEL SET for boundary M" << boundaries[i].first << "->M"
            << boundaries[i].second
            << ": the per-connection channel signature (forwarding direction + eth channel ids) differs across "
               "ranks. Every connection must resolve to the same channels/direction on every rank.";
    }
}

TEST(MultiHost, TestDualGalaxyControlPlaneInit) {
    if (!tt::tt_metal::MetalContext::instance().get_cluster().is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test is only for GALAXY");
        GTEST_SKIP();
    }
    const std::filesystem::path dual_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/dual_galaxy_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        dual_galaxy_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    expect_galaxy_corner_folding_check(*control_plane);

    check_asic_mapping_against_golden("TestDualGalaxyControlPlaneInit");
}

TEST(MultiHost, TestDualGalaxyControlPlaneInitFlipped) {
    if (!tt::tt_metal::MetalContext::instance().get_cluster().is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test is only for GALAXY");
        GTEST_SKIP();
    }
    const std::filesystem::path dual_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/dual_galaxy_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        dual_galaxy_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    expect_galaxy_corner_folding_check(*control_plane);

    check_asic_mapping_against_golden("TestDualGalaxyControlPlaneInitFlipped");
}

TEST(MultiHost, Test6uSplit8x2ControlPlaneInit) {
    if (!tt::tt_metal::MetalContext::instance().get_cluster().is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test is only for GALAXY");
        GTEST_SKIP();
    }
    const std::filesystem::path dual_8x2_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_8x2_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        dual_8x2_mesh_graph_desc_path,
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_asic_mapping_against_golden("Test6uSplit8x2ControlPlaneInit");
}

TEST(MultiHost, Test6uSplit4x4ControlPlaneInit) {
    if (!tt::tt_metal::MetalContext::instance().get_cluster().is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test is only for GALAXY");
        GTEST_SKIP();
    }
    const std::filesystem::path dual_4x4_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_4x4_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        dual_4x4_mesh_graph_desc_path,
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_asic_mapping_against_golden("Test6uSplit4x4ControlPlaneInit");
}

TEST(MultiHost, TestDualGalaxyFabric2DSanity) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::GALAXY) {
        log_info(tt::LogTest, "This test is only for GALAXY");
        GTEST_SKIP();
    }
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    // Validate control plane apis
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& intramesh_connections = get_all_intramesh_connections(control_plane);
    EXPECT_EQ(
        intramesh_connections.size(),
        896);  // 56 (connections for 8x8) * 2 (bidirectional) * 4 (connections per direction)
    for (const auto& [src_node_id, dst_node_id] : intramesh_connections) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_TRUE(direction.has_value());
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, *direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id);
        EXPECT_TRUE(!eth_chans.empty());
    }
}
TEST(MultiHost, TestDual2x4ControlPlaneInit) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::T3K) {
        log_info(tt::LogTest, "This test is only for T3K");
        GTEST_SKIP();
    }
    const std::filesystem::path dual_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_t3k_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        dual_galaxy_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_asic_mapping_against_golden("TestDual2x4ControlPlaneInit");
}

// Mock-cluster coverage for ControlPlane::validate_fabric_config_compatibility. dual_t3k is two 2x4 meshes
// inter-linked ALL_TO_ALL; both are 2D (FABRIC_2D), so the compatibility check must accept them (no throw)
// and each mesh must resolve to 2D. Replaces the old MeshGraph-only InterMesh*Compatible tests.
TEST(MultiHost, DualT3kInterMeshFabricConfigCompatibility) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::T3K) {
        log_info(tt::LogTest, "This test is only for T3K");
        GTEST_SKIP();
    }
    const std::filesystem::path dual_t3k_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_t3k_mesh_graph_descriptor.textproto";

    std::unique_ptr<ControlPlane> control_plane;
    EXPECT_NO_THROW({
        control_plane = make_control_plane(
            dual_t3k_mesh_graph_desc_path.string(),
            tt::tt_fabric::FabricConfig::FABRIC_2D,
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
        control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    });

    ASSERT_NE(control_plane, nullptr);
    EXPECT_EQ(control_plane->get_fabric_config(), tt::tt_fabric::FabricConfig::FABRIC_2D);
}

// Same logical dual-T3K (2x4) mapping as TestDual2x4ControlPlaneInit, but exercised against the
// physically distinct t3k_dual_host mock cluster (identical tray/asic_location/mesh/chip layout,
// different asic_ids and hostnames). Kept as a separate test so it carries its own golden file.
TEST(MultiHost, TestDual2x4T3kDualHostControlPlaneInit) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::T3K) {
        log_info(tt::LogTest, "This test is only for T3K");
        GTEST_SKIP();
    }
    const std::filesystem::path dual_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_t3k_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        dual_galaxy_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_asic_mapping_against_golden("TestDual2x4T3kDualHostControlPlaneInit");
}

// Verifies that ControlPlane APIs return values derived from the post-solving mapping (MappedChipInfo in
// fabric_node_id_to_mapping_), not from pre-solved mesh_graph, PSD, or local bindings. Uses discovery path
// (no set_custom_fabric_topology). Run with:
//   tt-run --mock-cluster-rank-binding
//   tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_dual_host/t3k_dual_host_cluster_desc_mapping.yaml
//   --rank-binding tests/tt_metal/distributed/config/dual_t3k_rank_bindings.yaml --mpi-args "--allow-run-as-root"
//   ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestDual2x4DiscoveryMappingDerivedAPIs"
TEST(MultiHost, TestDual2x4DiscoveryMappingDerivedAPIs) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::T3K) {
        log_info(tt::LogTest, "This test is only for T3K");
        GTEST_SKIP();
    }

    const auto& distributed_context = tt::tt_metal::MetalContext::instance().full_world_distributed_context();
    if (*distributed_context.size() < 2) {
        log_info(tt::LogTest, "This test requires 2+ MPI ranks (use tt-run with dual T3K rank binding)");
        GTEST_SKIP();
    }

    const std::filesystem::path dual_t3k_mesh_graph_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_t3k_mesh_graph_descriptor.textproto";

    // Discovery path: build_mapping, topology solving, chip info exchange, rebuild_host_rank_structs_from_mapping.
    // TopologyMapper populates mesh_host_rank_to_mpi_rank_ and mesh_host_rank_coord_ranges_ from MappedChipInfo only.
    auto control_plane = make_control_plane(
        dual_t3k_mesh_graph_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    auto my_rank = static_cast<int>(*distributed_context.rank());
    auto local_mesh_ids = control_plane->get_local_mesh_id_bindings();
    EXPECT_EQ(local_mesh_ids.size(), 1u) << "Dual 2x4 has one mesh per rank";

    MeshId local_mesh_id = local_mesh_ids[0];

    // get_distributed_context: built via get_mpi_rank_for_mesh_host_rank which uses mesh_host_rank_to_mpi_rank_
    // (populated from MappedChipInfo.mpi_rank)
    const auto& ctx = control_plane->get_distributed_context(local_mesh_id);
    EXPECT_EQ(static_cast<std::size_t>(*ctx->size()), 1u) << "Dual 2x4 has 1 host per mesh";

    // get_coord_range(LOCAL): uses mesh_host_rank_coord_ranges_ (built from MappedChipInfo.mesh_coord)
    MeshCoordinateRange local_coord_range = control_plane->get_coord_range(local_mesh_id, MeshScope::LOCAL);
    EXPECT_EQ(local_coord_range.shape()[0], 2u);
    EXPECT_EQ(local_coord_range.shape()[1], 4u);

    // get_physical_mesh_shape(LOCAL): uses mesh_host_ranks_ / coord ranges from mapping
    MeshShape local_shape = control_plane->get_physical_mesh_shape(local_mesh_id, MeshScope::LOCAL);
    EXPECT_EQ(local_shape[0], 2u);
    EXPECT_EQ(local_shape[1], 4u);

    // get_local_mesh_offset: uses get_coord_range(LOCAL) -> mapping-derived
    MeshCoordinate local_offset = control_plane->get_local_mesh_offset();
    EXPECT_EQ(local_offset[0], 0u);
    EXPECT_EQ(local_offset[1], 0u);

    // get_global_logical_bindings: built from get_mpi_rank_for_mesh_host_rank (mapping-derived)
    const auto& global_bindings = control_plane->get_global_logical_bindings();
    EXPECT_EQ(global_bindings.size(), 2u) << "Dual 2x4: mesh0 rank0, mesh1 rank1";

    // Verify mesh_id assignment: rank 0 -> mesh 0, rank 1 -> mesh 1 (from mapping)
    // Note: ctx->rank() is rank within the mesh's sub-context; for single-host meshes it is always 0
    if (my_rank == 0) {
        EXPECT_EQ(*local_mesh_id, 0u);
    } else if (my_rank == 1) {
        EXPECT_EQ(*local_mesh_id, 1u);
    }

    distributed_context.barrier();
    log_info(
        tt::LogTest,
        "TestDual2x4DiscoveryMappingDerivedAPIs: rank {} verified mapping-derived APIs (coord_range, shape, "
        "distributed_context, global_bindings)",
        my_rank);
}

TEST(MultiHost, TestDual2x4Fabric2DSanity) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::T3K) {
        log_info(tt::LogTest, "This test is only for T3K");
        GTEST_SKIP();
    }

    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();
}
TEST(MultiHost, TestSplit2x2ControlPlaneInit) {
    // A T3K split into 2 ranks of two N300 cards each.
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::N300_2x2);
    SKIP_UNLESS_WORLD_SIZE(2);
    const std::filesystem::path split_2x2_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_2x2_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        split_2x2_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_asic_mapping_against_golden("TestSplit2x2ControlPlaneInit");
}

TEST(MultiHost, TestSplit2x2Fabric2DSanity) {
    // A T3K split into 2 ranks of two N300 cards each.
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::N300_2x2);
    SKIP_UNLESS_WORLD_SIZE(2);
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& intermesh_connections = get_all_intermesh_connections(control_plane);
    EXPECT_EQ(intermesh_connections.size(), 8);  // Bidirectional
    for (const auto& [src_node_id, dst_node_id] : intermesh_connections) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_TRUE(direction.has_value());
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, *direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id);
        EXPECT_TRUE(!eth_chans.empty());
    }
}
TEST(MultiHost, TestBigMesh2x4ControlPlaneInit) {
    // A T3K split into 2 ranks of two N300 cards each.
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::N300_2x2);
    SKIP_UNLESS_WORLD_SIZE(2);
    const std::filesystem::path big_mesh_2x4_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_dual_host_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        big_mesh_2x4_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_asic_mapping_against_golden("TestBigMesh2x4ControlPlaneInit");
}

TEST(MultiHost, TestBigMesh2x4Fabric2DSanity) {
    // A T3K split into 2 ranks of two N300 cards each.
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::N300_2x2);
    SKIP_UNLESS_WORLD_SIZE(2);
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    // Validate control plane apis
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& intramesh_connections = get_all_intramesh_connections(control_plane);
    EXPECT_EQ(
        intramesh_connections.size(),
        40);  // 10 (connections for 2x4) * 2 (bidirectional) * 2 (connections per direction)
    for (const auto& [src_node_id, dst_node_id] : intramesh_connections) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_TRUE(direction.has_value());
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, *direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id);
        EXPECT_TRUE(!eth_chans.empty());
    }
}
TEST(MultiHost, Test32x4QuadGalaxyControlPlaneInit) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
            tt::tt_metal::ClusterType::BLACKHOLE_GALAXY &&
        !tt::tt_metal::MetalContext::instance().get_cluster().is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test is for Blackhole Galaxy (e.g. SP4 GLX mock) or UBB Galaxy");
        GTEST_SKIP();
    }
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/32x4_quad_bh_galaxy_torus_xy_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    expect_galaxy_corner_folding_check(*control_plane);

    check_asic_mapping_against_golden("Test32x4QuadGalaxyControlPlaneInit");
}

TEST(MultiHost, TestBHGalaxyTorusXYControlPlaneQueries) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
        log_info(tt::LogTest, "This test is only for Blackhole Galaxy");
        GTEST_SKIP();
    }
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& intramesh_connections = get_all_intramesh_connections(control_plane);
    // 64 devices * 4 edges per device * 2 links per edge
    EXPECT_EQ(intramesh_connections.size(), 64 * 4 * 2);
    FabricNodeId src_node_id(MeshId{0}, 0);
    MeshCoordinate src_mesh_coord(0, 0);
    FabricNodeId dst_node_id(MeshId{0}, 7);
    MeshCoordinate dst_mesh_coord(0, 7);
    FabricNodeId dst_node_id_2(MeshId{0}, 56);
    MeshCoordinate dst_mesh_coord_2(7, 0);
    // Validate XY Torus connectivity
    auto host_local_coord_range = control_plane.get_coord_range(MeshId{0}, MeshScope::LOCAL);
    if (host_local_coord_range.contains(src_mesh_coord)) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        TT_FATAL(direction.has_value(), "No direction found");
        EXPECT_EQ(*direction, RoutingDirection::W);
        const auto& direction_2 = control_plane.get_forwarding_direction(src_node_id, dst_node_id_2);
        TT_FATAL(direction_2.has_value(), "No direction found");
        EXPECT_EQ(*direction_2, RoutingDirection::N);
        const auto& reverse_direction_2 = control_plane.get_forwarding_direction(dst_node_id_2, src_node_id);
        TT_FATAL(reverse_direction_2.has_value(), "No reverse direction found");
        EXPECT_EQ(*reverse_direction_2, RoutingDirection::S);
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, *direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
        const auto& eth_chans_by_direction_2 =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id_2, *direction_2);
        EXPECT_TRUE(!eth_chans_by_direction_2.empty());
        const auto& reverse_eth_chans_by_direction_2 =
            control_plane.get_forwarding_eth_chans_to_chip(dst_node_id_2, src_node_id, *reverse_direction_2);
        EXPECT_TRUE(!reverse_eth_chans_by_direction_2.empty());
    } else {
        TT_FATAL(host_local_coord_range.contains(dst_mesh_coord), "Dst mesh coord not in local range");
        const auto& reverse_direction = control_plane.get_forwarding_direction(dst_node_id, src_node_id);
        TT_FATAL(reverse_direction.has_value(), "No reverse direction found");
        EXPECT_EQ(*reverse_direction, RoutingDirection::E);
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(dst_node_id, src_node_id, *reverse_direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
    }
}

TEST(MultiHost, Test32x4QuadGalaxyFabric2DSanity) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
            tt::tt_metal::ClusterType::BLACKHOLE_GALAXY &&
        !tt::tt_metal::MetalContext::instance().get_cluster().is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test is for Blackhole Galaxy (e.g. SP4 GLX mock) or UBB Galaxy");
        GTEST_SKIP();
    }
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    // Validate control plane apis
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto fabric_type = get_fabric_type(tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY, true);

    FabricNodeId src_node_id(MeshId{0}, 3);  // On host rank 0
    MeshCoordinate src_mesh_coord(0, 3);
    FabricNodeId dst_node_id(MeshId{0}, 96);  // On host rank 3
    MeshCoordinate dst_mesh_coord(0, 96);

    RoutingDirection expected_direction;
    RoutingDirection expected_reverse_direction;
    if (fabric_type == tt::tt_fabric::FabricType::TORUS_XY) {
        expected_direction = RoutingDirection::N;
        expected_reverse_direction = RoutingDirection::S;
    } else {
        expected_direction = RoutingDirection::S;
        expected_reverse_direction = RoutingDirection::N;
    }

    auto host_local_coord_range = control_plane.get_coord_range(MeshId{0}, MeshScope::LOCAL);
    if (host_local_coord_range.contains(src_mesh_coord)) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_EQ(direction, expected_direction);

        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, expected_direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id);
        EXPECT_TRUE(!eth_chans.empty());
    }

    if (host_local_coord_range.contains(dst_mesh_coord)) {
        const auto& reverse_direction = control_plane.get_forwarding_direction(dst_node_id, src_node_id);
        EXPECT_EQ(reverse_direction, expected_reverse_direction);

        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(dst_node_id, src_node_id);
        EXPECT_TRUE(!eth_chans.empty());
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(dst_node_id, src_node_id, expected_reverse_direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
    }
}
TEST(MultiHost, TestQuadGalaxyControlPlaneInit) {
    if (!tt::tt_metal::MetalContext::instance().get_cluster().is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test is only for GALAXY");
        GTEST_SKIP();
    }
    const std::filesystem::path quad_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/quad_galaxy_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        quad_galaxy_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    expect_galaxy_corner_folding_check(*control_plane);

    check_asic_mapping_against_golden("TestQuadGalaxyControlPlaneInit");
}

TEST(MultiHost, TestQuadGalaxyFabric2DSanity) {
    if (!tt::tt_metal::MetalContext::instance().get_cluster().is_ubb_galaxy()) {
        log_info(tt::LogTest, "This test is only for GALAXY");
        GTEST_SKIP();
    }
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    // Validate control plane apis
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto fabric_type = get_fabric_type(tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY, true);

    FabricNodeId src_node_id(MeshId{0}, 3);  // On host rank 0
    MeshCoordinate src_mesh_coord(0, 3);
    FabricNodeId dst_node_id(MeshId{0}, 12);  // On host rank 3
    MeshCoordinate dst_mesh_coord(0, 12);

    RoutingDirection expected_direction;
    RoutingDirection expected_reverse_direction;
    if (fabric_type == tt::tt_fabric::FabricType::TORUS_XY) {
        expected_direction = RoutingDirection::W;
        expected_reverse_direction = RoutingDirection::E;
    } else {
        expected_direction = RoutingDirection::E;
        expected_reverse_direction = RoutingDirection::W;
    }

    auto host_local_coord_range = control_plane.get_coord_range(MeshId{0}, MeshScope::LOCAL);
    if (host_local_coord_range.contains(src_mesh_coord)) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_EQ(direction, expected_direction);

        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, expected_direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id);
        EXPECT_TRUE(!eth_chans.empty());
    }

    if (host_local_coord_range.contains(dst_mesh_coord)) {
        const auto& reverse_direction = control_plane.get_forwarding_direction(dst_node_id, src_node_id);
        EXPECT_EQ(reverse_direction, expected_reverse_direction);

        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(dst_node_id, src_node_id);
        EXPECT_TRUE(!eth_chans.empty());
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(dst_node_id, src_node_id, expected_reverse_direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
    }
}
TEST(MultiHost, TestBHQB4x4ControlPlaneInit) {
    // This test is intended for Blackhole 4x4 mesh spanning 2x2 hosts (BHQB)
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::P150_X4) {
        log_info(tt::LogTest, "This test is only for Blackhole QuietBox (BHQB)");
        GTEST_SKIP();
    }

    const std::filesystem::path bhqb_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/bh_qb_4x4_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        bhqb_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_asic_mapping_against_golden("TestBHQB4x4ControlPlaneInit");
}

TEST(MultiHost, TestBHQB4x4Fabric2DSanity) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::P150_X4) {
        log_info(tt::LogTest, "This test is only for Blackhole QuietBox (BHQB)");
        GTEST_SKIP();
    }

    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();

    // 4x4 torus has 32 unique undirected adjacencies: (horizontal 16 + vertical 16)
    // With bidirectional and 2 ethernet channels per direction -> 32 * 2 * 2 = 128
    const auto& intramesh_connections = get_all_intramesh_connections(control_plane);
    EXPECT_EQ(intramesh_connections.size(), 128);

    for (const auto& [src_node_id, dst_node_id] : intramesh_connections) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_TRUE(direction.has_value());

        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, *direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());

        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id);
        EXPECT_TRUE(!eth_chans.empty());
    }
}
TEST(MultiHost, TestClosetBox3PodTTSwitchControlPlaneInit) {
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::T3K);
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/wh_closetbox_3pod_ttswitch_mgd.textproto";
    auto control_plane = make_control_plane(
        mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    check_asic_mapping_against_golden("TestClosetBox3PodTTSwitchControlPlaneInit");
}

TEST(MultiHost, TestBHQB4x4RelaxedControlPlaneInit) {
    // This test is intended for Blackhole 4x4 mesh spanning 2x2 hosts (BHQB)
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::P150_X4) {
        log_info(tt::LogTest, "This test is only for Blackhole QuietBox (BHQB)");
        GTEST_SKIP();
    }

    // Get the mesh graph descriptor path for the BHQB 4x4 mesh
    const std::filesystem::path bhqb_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/bh_qb_4x4_relaxed_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        bhqb_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    check_asic_mapping_against_golden("TestBHQB4x4RelaxedControlPlaneInit");
}

TEST(MultiHost, TestClosetBox3PodTTSwitchAPIs) {
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::T3K);
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/wh_closetbox_3pod_ttswitch_mgd.textproto";

    auto control_plane = make_control_plane(
        mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    const auto& mesh_graph = control_plane->get_mesh_graph();

    // ========== MeshGraph API Tests ==========
    // Test get_switch_ids()
    const auto& switch_ids = mesh_graph.get_switch_ids();
    ASSERT_EQ(switch_ids.size(), 1) << "Should have exactly 1 switch";
    EXPECT_EQ(*switch_ids[0], 3) << "Switch ID should be 0";

    SwitchId switch_id = switch_ids[0];
    MeshId switch_mesh_id = MeshId(*switch_id);

    EXPECT_EQ(*switch_id, 3) << "Switch should have a mapped mesh_id";
    // Verify switch mesh_id is unique (not used by regular meshes)
    const auto& all_mesh_ids = mesh_graph.get_all_mesh_ids();
    size_t switch_mesh_id_count = 0;
    for (const auto& mesh_id : all_mesh_ids) {
        if (mesh_id == switch_mesh_id) {
            switch_mesh_id_count++;
        }
    }
    EXPECT_EQ(switch_mesh_id_count, 1) << "Switch mesh_id should be unique";

    // Test get_meshes_connected_to_switch()
    const auto& connected_meshes = mesh_graph.get_meshes_connected_to_switch(switch_id);
    EXPECT_EQ(connected_meshes.size(), 3) << "Switch should be connected to 3 meshes";

    // Verify connected meshes are the expected ones (mesh_ids 0, 1, 2)
    std::set<uint32_t> connected_mesh_id_values;
    for (const auto& mesh_id : connected_meshes) {
        connected_mesh_id_values.insert(*mesh_id);
    }
    EXPECT_EQ(connected_mesh_id_values.size(), 3) << "Should have 3 unique connected meshes";
    EXPECT_TRUE(connected_mesh_id_values.contains(0));
    EXPECT_TRUE(connected_mesh_id_values.contains(1));
    EXPECT_TRUE(connected_mesh_id_values.contains(2));

    // Test is_mesh_connected_to_switch() for each connected mesh
    for (const auto& mesh_id : connected_meshes) {
        EXPECT_TRUE(mesh_graph.is_mesh_connected_to_switch(mesh_id, switch_id))
            << "Mesh " << *mesh_id << " should be connected to switch";
    }

    // Test is_mesh_connected_to_switch() for non-connected mesh (if any exists)
    // In this topology, all meshes are connected to the switch, so we test with a non-existent mesh_id
    MeshId non_existent_mesh_id(999);
    EXPECT_FALSE(mesh_graph.is_mesh_connected_to_switch(non_existent_mesh_id, switch_id))
        << "Non-existent mesh should not be connected to switch";

    // Test get_switch_for_mesh() for each connected mesh
    for (const auto& mesh_id : connected_meshes) {
        auto switch_for_mesh = mesh_graph.get_switch_for_mesh(mesh_id);
        ASSERT_TRUE(switch_for_mesh.has_value()) << "Mesh " << *mesh_id << " should have a connected switch";
        EXPECT_EQ(*switch_for_mesh.value(), *switch_id) << "Mesh " << *mesh_id << " should be connected to switch 0";
    }

    // Test get_switch_for_mesh() for non-connected mesh
    auto switch_for_non_existent = mesh_graph.get_switch_for_mesh(non_existent_mesh_id);
    EXPECT_FALSE(switch_for_non_existent.has_value()) << "Non-existent mesh should not have a switch";

    // Test that switch mesh_id works with other MeshGraph APIs
    const auto& host_ranks = mesh_graph.get_host_ranks(switch_mesh_id);
    EXPECT_EQ(host_ranks.size(), 1) << "Switch should have exactly 1 host rank (single host constraint)";

    const auto& chip_ids = mesh_graph.get_chip_ids(switch_mesh_id);
    EXPECT_EQ(chip_ids.size(), 8) << "Switch should have 2*4=8 chips";

    const auto& mesh_shape = mesh_graph.get_mesh_shape(switch_mesh_id);
    EXPECT_EQ(mesh_shape, MeshShape(2, 4)) << "Switch should have 2x4 shape";

    // Test coord range for switch
    const auto& coord_range = mesh_graph.get_coord_range(switch_mesh_id);
    EXPECT_EQ(coord_range, MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(1, 3)))
        << "Switch should have coord range (0,0) to (1,3)";

    // Test host rank for chips in switch
    for (uint32_t chip_id = 0; chip_id < 8; ++chip_id) {
        auto host_rank = mesh_graph.get_host_rank_for_chip(switch_mesh_id, chip_id);
        EXPECT_EQ(*host_rank, MeshHostRankId{0}) << "All switch chips should be on host rank 0";
    }

    // Configure routing tables to generate ASIC mapping file for golden file comparison
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_asic_mapping_against_golden("TestClosetBox3PodTTSwitchAPIs");
}

TEST(MultiHost, BHDualGalaxyControlPlaneInit) {
    // This test is intended for 2 meshes, each 4x8 Blackhole mesh connected with 2 connections
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
        log_info(tt::LogTest, "This test is only for Blackhole Galaxy");
        GTEST_SKIP();
    }
    const std::filesystem::path dual_bh_galaxy_experimental_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_bh_galaxy_experimental_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        dual_bh_galaxy_experimental_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_asic_mapping_against_golden("BHDualGalaxyControlPlaneInit");
}

// Golden check for the inter-mesh port-determination result on the SC16 Blitz decode superpod (16-host /
// 64-mesh ring). Unlike the SC36 Aisle D subtorus slices (which cut torus edges and leave one-sided
// boundaries that fatal), this ring closes, so every requested boundary resolves and the golden comparison
// actually runs. Guards against the port assignment changing or becoming host-dependent (see the
// deterministic neighbor/exit-node ordering in ControlPlane).
TEST(MultiHost, SC16BlitzSuperpodIntermeshPortAssignment) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
        log_info(tt::LogTest, "This test is only for Blackhole Galaxy");
        GTEST_SKIP();
    }
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/"
        "fabric_cpu_only_blitz_superpod_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    check_intermesh_port_assignment_against_golden("SC16BlitzSuperpod_intermesh");
}

namespace {
// Hardcoded full-mesh pin profiles (chip_id -> tray_id, asic_location). Each 4x4 mesh must
// match the even or odd profile exactly — all 16 chips are checked per mesh.
struct ExpectedPin {
    std::uint32_t chip_id;
    std::uint32_t tray_id;
    std::uint32_t asic_location;
};
constexpr std::array<ExpectedPin, 16> even_mesh_pins_rev_c = {{
    {0, 1, 3},
    {1, 1, 7},
    {2, 2, 7},
    {3, 2, 3},
    {4, 1, 4},
    {5, 1, 8},
    {6, 2, 8},
    {7, 2, 4},
    {8, 3, 4},
    {9, 3, 8},
    {10, 4, 8},
    {11, 4, 4},
    {12, 3, 3},
    {13, 3, 7},
    {14, 4, 7},
    {15, 4, 3},
}};
constexpr std::array<ExpectedPin, 16> odd_mesh_pins_rev_c = {{
    {0, 3, 2},
    {1, 3, 6},
    {2, 4, 6},
    {3, 4, 2},
    {4, 3, 1},
    {5, 3, 5},
    {6, 4, 5},
    {7, 4, 1},
    {8, 1, 1},
    {9, 1, 5},
    {10, 2, 5},
    {11, 2, 1},
    {12, 1, 2},
    {13, 1, 6},
    {14, 2, 6},
    {15, 2, 2},
}};
constexpr std::array<ExpectedPin, 16> even_mesh_pins_rev_ab = {{
    {0, 1, 3},
    {1, 1, 7},
    {2, 3, 7},
    {3, 3, 3},
    {4, 1, 4},
    {5, 1, 8},
    {6, 3, 8},
    {7, 3, 4},
    {8, 2, 4},
    {9, 2, 8},
    {10, 4, 8},
    {11, 4, 4},
    {12, 2, 3},
    {13, 2, 7},
    {14, 4, 7},
    {15, 4, 3},
}};
constexpr std::array<ExpectedPin, 16> odd_mesh_pins_rev_ab = {{
    {0, 2, 2},
    {1, 2, 6},
    {2, 4, 6},
    {3, 4, 2},
    {4, 2, 1},
    {5, 2, 5},
    {6, 4, 5},
    {7, 4, 1},
    {8, 1, 1},
    {9, 1, 5},
    {10, 3, 5},
    {11, 3, 1},
    {12, 1, 2},
    {13, 1, 6},
    {14, 3, 6},
    {15, 3, 2},
}};

}  // namespace

// Subtorus 4x4 pipeline rings (8/32/40-stage): every pinned chip must land on the exact
// (tray_id, asic_location) from the hardcoded even/odd full-mesh profiles below. Uses the
// MetalContext control plane (same instance as ControlPlaneFixture tests in the tt-run filter).
// RevC vs RevAB pin tables differ by trays 2/3 via psd.is_bh_galaxy_rev_c().
TEST(MultiHost, TestSubtorus4x4PipelineMgdPinningsExact) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
        GTEST_SKIP() << "Subtorus 4x4 pipeline pinning check requires a Blackhole Galaxy mock cluster";
    }

    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_router_tests::fabric_config_for_active_mgd(),
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();

    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const auto& distributed_context = tt::tt_metal::MetalContext::instance().full_world_distributed_context();
    const bool log_on_rank0 = *distributed_context.rank() == 0;

    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto& psd = control_plane.get_physical_system_descriptor();
    const auto& even_mesh_pins = psd.is_bh_galaxy_rev_c() ? even_mesh_pins_rev_c : even_mesh_pins_rev_ab;
    const auto& odd_mesh_pins = psd.is_bh_galaxy_rev_c() ? odd_mesh_pins_rev_c : odd_mesh_pins_rev_ab;
    const char* rev_label = psd.is_bh_galaxy_rev_c() ? "revC" : "revAB";
    auto mesh_ids = mesh_graph.get_mesh_ids();
    std::sort(mesh_ids.begin(), mesh_ids.end());

    if (log_on_rank0) {
        const std::string mgd_path = rtoptions.is_custom_fabric_mesh_graph_desc_path_specified()
                                         ? rtoptions.get_custom_fabric_mesh_graph_desc_path()
                                         : "<default>";
        log_info(
            tt::LogTest,
            "TestSubtorus4x4PipelineMgdPinningsExact: MetalContext control plane, MGD={}, {}, checking all {} pins "
            "per matched profile across {} 4x4 meshes",
            mgd_path,
            rev_label,
            even_mesh_pins.size(),
            mesh_ids.size());
    }

    std::size_t total_pin_checks = 0;

    auto verify_all_pins = [&](MeshId mesh_id, const auto& pins, std::string_view profile_name) {
        if (log_on_rank0) {
            log_info(
                tt::LogTest,
                "Mesh {}: verifying all {} {} pins (chips 0-15)",
                mesh_id.get(),
                pins.size(),
                profile_name);
        }
        for (const auto& pin : pins) {
            const FabricNodeId fabric_node_id(mesh_id, pin.chip_id);
            const auto asic_id = control_plane.get_asic_id_from_fabric_node_id(fabric_node_id);
            const auto actual_tray = *psd.get_tray_id(asic_id);
            const auto actual_loc = *psd.get_asic_location(asic_id);
            if (log_on_rank0) {
                log_info(
                    tt::LogTest,
                    "  pin check {} M{} chip {} -> tray {} loc {} (expected tray {} loc {})",
                    profile_name,
                    mesh_id.get(),
                    pin.chip_id,
                    actual_tray,
                    actual_loc,
                    pin.tray_id,
                    pin.asic_location);
            }
            EXPECT_EQ(actual_tray, pin.tray_id)
                << fabric_node_id << " tray_id (" << profile_name << " pin tray " << pin.tray_id << ")";
            EXPECT_EQ(actual_loc, pin.asic_location)
                << fabric_node_id << " asic_location (" << profile_name << " pin loc " << pin.asic_location << ")";
            ++total_pin_checks;
        }
    };

    // Actual (tray_id, asic_location) for every chip of a mesh, indexed by chip_id.
    auto actual_mesh_layout = [&](MeshId mesh_id) {
        std::array<std::pair<std::uint32_t, std::uint32_t>, 16> layout{};
        for (std::uint32_t chip_id = 0; chip_id < layout.size(); ++chip_id) {
            const FabricNodeId fabric_node_id(mesh_id, chip_id);
            const auto asic_id = control_plane.get_asic_id_from_fabric_node_id(fabric_node_id);
            layout[chip_id] = {*psd.get_tray_id(asic_id), *psd.get_asic_location(asic_id)};
        }
        return layout;
    };

    auto count_profile_mismatches = [](const auto& layout, const auto& pins) {
        std::size_t mismatches = 0;
        for (const auto& pin : pins) {
            const auto& [actual_tray, actual_loc] = layout[pin.chip_id];
            if (actual_tray != pin.tray_id || actual_loc != pin.asic_location) {
                ++mismatches;
            }
        }
        return mismatches;
    };

    for (const MeshId mesh_id : mesh_ids) {
        ASSERT_EQ(mesh_graph.get_mesh_shape(mesh_id).mesh_size(), 16u)
            << "mesh " << mesh_id.get() << " must be 4x4 (16 ASICs)";

        const auto layout = actual_mesh_layout(mesh_id);
        const std::size_t even_mismatches = count_profile_mismatches(layout, even_mesh_pins);
        const std::size_t odd_mismatches = count_profile_mismatches(layout, odd_mesh_pins);
        const bool even_profile_matches = even_mismatches == 0;
        const bool odd_profile_matches = odd_mismatches == 0;

        const bool matches_either_profile = even_profile_matches || odd_profile_matches;
        if (!matches_either_profile) {
            // Dump the full actual layout next to both expected profiles so the closest profile and the
            // exact deviating chips are visible without re-running under a debugger.
            const auto& closest_pins = (even_mismatches <= odd_mismatches) ? even_mesh_pins : odd_mesh_pins;
            const char* closest_name = (even_mismatches <= odd_mismatches) ? "even-mesh" : "odd-mesh";
            log_error(
                tt::LogTest,
                "Mesh {} ({}) matches neither profile: {}/{} chips differ from even-mesh, {}/{} from odd-mesh "
                "(closest: {})",
                mesh_id.get(),
                rev_label,
                even_mismatches,
                even_mesh_pins.size(),
                odd_mismatches,
                odd_mesh_pins.size(),
                closest_name);
            for (std::uint32_t chip_id = 0; chip_id < layout.size(); ++chip_id) {
                const auto& [actual_tray, actual_loc] = layout[chip_id];
                const auto& even_pin = even_mesh_pins[chip_id];
                const auto& odd_pin = odd_mesh_pins[chip_id];
                const auto& closest_pin = closest_pins[chip_id];
                const bool differs = actual_tray != closest_pin.tray_id || actual_loc != closest_pin.asic_location;
                log_error(
                    tt::LogTest,
                    "  M{} chip {:>2} -> tray {} loc {} | even expects tray {} loc {} | odd expects tray {} loc {}{}",
                    mesh_id.get(),
                    chip_id,
                    actual_tray,
                    actual_loc,
                    even_pin.tray_id,
                    even_pin.asic_location,
                    odd_pin.tray_id,
                    odd_pin.asic_location,
                    differs ? "  <== MISMATCH vs closest" : "");
            }
        }
        EXPECT_TRUE(matches_either_profile)
            << "mesh " << mesh_id.get() << " must match the even-mesh or odd-mesh pin profile (" << even_mismatches
            << " chips differ from even-mesh, " << odd_mismatches << " from odd-mesh)";

        if (even_profile_matches) {
            verify_all_pins(mesh_id, even_mesh_pins, "even-mesh");
        } else if (odd_profile_matches) {
            verify_all_pins(mesh_id, odd_mesh_pins, "odd-mesh");
        }
    }

    if (log_on_rank0) {
        log_info(
            tt::LogTest,
            "TestSubtorus4x4PipelineMgdPinningsExact: completed {} pin checks ({} pins per matched profile)",
            total_pin_checks,
            even_mesh_pins.size());
    }
}

// [RING,RING] 4x4 prefill carve (ci/sc4_4x4_rr_mgd.textproto, ci/sc2_4x4_rr_mgd.textproto): even meshes are the
// single-host in-Galaxy tori (the even-mesh pin profile), odd meshes are seam tori (the odd-mesh profile) whose
// rows 0-1 and 2-3 sit on two different hosts, and every pair of neighbouring stages shares 8 inter-mesh links.
// The meshes form a chain, with no wrap from the last stage.
TEST(MultiHost, TestSubtorus4x4RingRingPrefillMgd) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
        GTEST_SKIP() << "[RING,RING] prefill carve check requires a Blackhole Galaxy mock cluster";
    }

    tt::tt_metal::MetalContext::instance().set_default_fabric_topology();
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_router_tests::fabric_config_for_active_mgd(),
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto& psd = control_plane.get_physical_system_descriptor();
    const auto& even_mesh_pins = psd.is_bh_galaxy_rev_c() ? even_mesh_pins_rev_c : even_mesh_pins_rev_ab;
    const auto& odd_mesh_pins = psd.is_bh_galaxy_rev_c() ? odd_mesh_pins_rev_c : odd_mesh_pins_rev_ab;

    auto mesh_ids = mesh_graph.get_mesh_ids();
    std::sort(mesh_ids.begin(), mesh_ids.end());
    ASSERT_GE(mesh_ids.size(), 3u) << "a prefill carve needs at least torus, seam, torus";

    constexpr std::uint32_t torus_side = 4;
    for (const MeshId mesh_id : mesh_ids) {
        ASSERT_EQ(mesh_graph.get_mesh_shape(mesh_id), MeshShape(torus_side, torus_side))
            << "mesh " << mesh_id.get() << " must be 4x4";
        const bool seam = (mesh_id.get() % 2) == 1;
        const auto& pins = seam ? odd_mesh_pins : even_mesh_pins;

        // Every chip sits where the profile says: even meshes on ASICs {3,4,7,8}, odd meshes on {1,2,5,6}.
        std::array<std::string, torus_side * torus_side> host_of_chip;
        for (const auto& pin : pins) {
            const auto asic_id = control_plane.get_asic_id_from_fabric_node_id(FabricNodeId(mesh_id, pin.chip_id));
            EXPECT_EQ(*psd.get_tray_id(asic_id), pin.tray_id) << "mesh " << mesh_id.get() << " chip " << pin.chip_id;
            EXPECT_EQ(*psd.get_asic_location(asic_id), pin.asic_location)
                << "mesh " << mesh_id.get() << " chip " << pin.chip_id;
            host_of_chip[pin.chip_id] = psd.get_host_name_for_asic(asic_id);
        }

        std::set<std::string> hosts(host_of_chip.begin(), host_of_chip.end());
        if (!seam) {
            EXPECT_EQ(hosts.size(), 1u) << "in-Galaxy torus " << mesh_id.get() << " must sit on one host";
            continue;
        }
        // Seam torus: tensor rows 0-1 on one host, rows 2-3 on the other (host_topology [2,1]).
        EXPECT_EQ(hosts.size(), 2u) << "seam torus " << mesh_id.get() << " must span two hosts";
        for (std::uint32_t row = 0; row < torus_side; ++row) {
            for (std::uint32_t col = 0; col < torus_side; ++col) {
                EXPECT_EQ(host_of_chip[(row * torus_side) + col], host_of_chip[(row / 2) * 2 * torus_side])
                    << "seam torus " << mesh_id.get() << " row " << row << " col " << col;
            }
        }
        EXPECT_NE(host_of_chip[0], host_of_chip[2 * torus_side])
            << "seam torus " << mesh_id.get() << " rows 0-1 and 2-3 are on the same host";
    }

    // Collective: every rank agrees on each boundary's resolved pairs before the rank-0 count below.
    expect_intermesh_resolved_pairs_consistent_across_ranks(control_plane);
    if (*tt::tt_metal::MetalContext::instance().full_world_distributed_context().rank() != 0) {
        return;
    }
    const auto boundaries = requested_intermesh_boundaries(control_plane);
    std::set<std::pair<std::uint32_t, std::uint32_t>> neighbour_pairs;
    for (const auto& [src, dst] : boundaries) {
        neighbour_pairs.emplace(std::min(src, dst), std::max(src, dst));
        EXPECT_EQ(std::max(src, dst) - std::min(src, dst), 1u) << "M" << src << " -> M" << dst << " is not a chain hop";
        const auto resolved =
            control_plane.get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(MeshId{src}, MeshId{dst}).size();
        EXPECT_EQ(resolved, 8u) << "M" << src << " -> M" << dst << " must resolve 8 inter-mesh links";
    }
    EXPECT_EQ(neighbour_pairs.size(), mesh_ids.size() - 1) << "stages must form a chain with no wrap";
}

// CPU-only channel-rule check on the SC20 80-mesh Blitz decode ring (relaxed policy). Verifies the relaxed
// rule -- every requested inter-mesh boundary resolves at least one channel -- and reports the fulfilled-vs-
// dropped channel tally produced by the round-robin allocator (dropped channels are the expected torus-wrap
// shortfall, which is non-fatal in relaxed mode).
TEST(MultiHost, SC20RelaxedChannelRules) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
        log_info(tt::LogTest, "This test is only for Blackhole Galaxy");
        GTEST_SKIP();
    }
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "models/demos/deepseek_v3_b1/scaleout_configs/blitz_decode_mesh_graph_descriptor_supercluster_20.textproto";
    auto control_plane = make_control_plane(
        mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    // Collective (runs on every rank, before the rank-0-only tally below): every rank must agree on the
    // resolved count and pair set for each boundary. Catches the rank-divergent-count deadlock class
    // (Finding A) and nondeterministic peer ordering (Finding E) even on this "clean" ring topology, so it
    // fails fast on regression instead of hanging.
    expect_intermesh_resolved_pairs_consistent_across_ranks(*control_plane);

    // Assert/report on rank 0 (it holds the merged all-mesh exit/peer pairs).
    if (*tt::tt_metal::MetalContext::instance().full_world_distributed_context().rank() != 0) {
        return;
    }
    const auto& mesh_graph = control_plane->get_mesh_graph();
    std::size_t boundaries = 0, fully_fulfilled = 0, total_requested = 0, total_resolved = 0;
    for (const auto& [src_mesh, dst_to_count] : mesh_graph.get_requested_intermesh_connections()) {
        for (const auto& [dst_mesh, requested] : dst_to_count) {
            const std::size_t resolved = control_plane
                                             ->get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(
                                                 tt::tt_fabric::MeshId{src_mesh}, tt::tt_fabric::MeshId{dst_mesh})
                                             .size();
            EXPECT_GE(resolved, 1u) << "Relaxed rule violated: boundary M" << src_mesh << "->M" << dst_mesh
                                    << " resolved 0 channels (every requested connection must resolve >= 1).";
            ++boundaries;
            total_requested += requested;
            total_resolved += resolved;
            if (resolved >= requested) {
                ++fully_fulfilled;
            }
        }
    }
    const std::size_t dropped = total_requested > total_resolved ? total_requested - total_resolved : 0;
    log_info(
        tt::LogTest,
        "SC20 relaxed channel tally: {} boundaries ({} fully fulfilled), {} channels requested, {} resolved, "
        "{} dropped.",
        boundaries,
        fully_fulfilled,
        total_requested,
        total_resolved,
        dropped);
    EXPECT_GT(boundaries, 0u) << "No requested inter-mesh connections found (MGD not loaded?).";
}

// CPU-only strict-count check on the SC20 ring: every boundary requests exactly 2 channels with STRICT
// policy. Control-plane init hard-fails if any strict boundary cannot resolve its full requested count, so a
// clean build already means strict passed; we additionally assert each boundary resolved its 2 channels.
TEST(MultiHost, SC20Strict2Connections) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
        log_info(tt::LogTest, "This test is only for Blackhole Galaxy");
        GTEST_SKIP();
    }
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/blitz_decode_supercluster_20_count2_strict.textproto";
    // Strict validation throws during init if any boundary under-resolves; reaching the asserts means it held.
    auto control_plane = make_control_plane(
        mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    // Collective (every rank): strict init throwing on only a subset of ranks is exactly the dual_4x16
    // deadlock. Assert all ranks agree on each boundary's resolved count/pair set before the rank-0 tally
    // below, so a rank-divergent miscount (Finding A) or nondeterministic order (Finding E) fails fast.
    expect_intermesh_resolved_pairs_consistent_across_ranks(*control_plane);

    if (*tt::tt_metal::MetalContext::instance().full_world_distributed_context().rank() != 0) {
        return;
    }
    const auto& mesh_graph = control_plane->get_mesh_graph();
    std::size_t boundaries = 0;
    for (const auto& [src_mesh, dst_to_count] : mesh_graph.get_requested_intermesh_connections()) {
        for (const auto& [dst_mesh, requested] : dst_to_count) {
            const std::size_t resolved = control_plane
                                             ->get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(
                                                 tt::tt_fabric::MeshId{src_mesh}, tt::tt_fabric::MeshId{dst_mesh})
                                             .size();
            EXPECT_EQ(resolved, static_cast<std::size_t>(requested))
                << "Strict boundary M" << src_mesh << "->M" << dst_mesh << " resolved " << resolved << " of "
                << requested << " requested.";
            ++boundaries;
        }
    }
    log_info(
        tt::LogTest, "SC20 strict(count=2) passed: {} boundaries each resolved their requested channels.", boundaries);
    EXPECT_GT(boundaries, 0u) << "No requested inter-mesh connections found (MGD not loaded?).";
}

// Dedicated Finding-A reproducer on the dual_4x16 pod boundary (M0<->M1: 2 cables x 2 channels, meshes
// split across hosts) -- see tt_metal/fabric/intermesh_dual_galaxy_asymmetry_findings.md, "Test cases to
// guard this" #2. This is the SAME failing boundary as the strict dual_4x16_blitz_test, but loaded from a
// RELAXED copy of the MGD so control-plane init only WARNS on the miscount instead of TT_THROW-ing on a
// subset of ranks. That distinction is the whole point: under the STRICT policy the per-mesh-pair validation
// throws on the M1-owning ranks DURING init (before any test body runs) and the surviving ranks block at the
// next MPI collective -> the process deadlocks, so no assertion can ever observe the bug. With RELAXED, init
// completes on every rank and the collective helper below runs, so Finding A surfaces as a clean, uniform
// test failure (all ranks agree min=3, max=4 after the all_reduce) rather than a hang.
//
// Run on the SC4 single-pod BH galaxy mock (4 MPI ranks: M0 and M1 split across hosts). Once Finding A is
// fixed (rank-consistent resolved count), this test PASSES and becomes the regression guard.
TEST(MultiHost, TestDual4x16RelaxedFindingAConsistency) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
        log_info(tt::LogTest, "This test is only for Blackhole Galaxy (SC4 single-pod dual_4x16 mock)");
        GTEST_SKIP();
    }
    const std::filesystem::path mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_4x16_blitz_test_relaxed.textproto";
    // RELAXED policy: an under-resolve only warns, so init does not throw and every rank reaches the helper.
    auto control_plane = make_control_plane(
        mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    // The direct Finding-A capture: every rank must agree on the M0<->M1 resolved count and pair set.
    // Pre-fix this fails with min=3 (M1 ranks) vs max=4 (rank 0); post-fix all ranks agree.
    expect_intermesh_resolved_pairs_consistent_across_ranks(*control_plane);
}

TEST(MultiHost, BHDualGalaxyFabric2DSanity) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() !=
        tt::tt_metal::ClusterType::BLACKHOLE_GALAXY) {
        log_info(tt::LogTest, "This test is only for Blackhole Galaxy (4x8)");
        GTEST_SKIP();
    }

    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();

    control_plane.print_routing_tables();

    // Test Z direction functionality
    // routing_direction_to_eth_direction always returns Z for RoutingDirection::Z (regardless of assign_z_direction)
    EXPECT_EQ(
        control_plane.routing_direction_to_eth_direction(RoutingDirection::Z),
        static_cast<eth_chan_directions>(eth_chan_directions::Z));

    // Verify get_forwarding_eth_chans_to_chip can handle Z direction
    // (This will return empty if no Z connections exist, but should not crash)
    const auto& intramesh_connections = get_all_intramesh_connections(control_plane);
    for (const auto& [src_node_id, dst_node_id] : intramesh_connections) {
        const auto& z_chans =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, RoutingDirection::Z);
        // Z direction channels may be empty if no Z connections exist, which is expected
        // The important thing is that the API doesn't crash
    }

    // Verify channels 8 and 9 are associated with Z direction when appropriate
    // Check if any fabric node has channels 8 or 9 assigned to Z direction
    const auto& mesh_ids = control_plane.get_mesh_graph().get_mesh_ids();
    size_t z_channel_count = 0;
    for (const auto& mesh_id : mesh_ids) {
        const auto& chip_ids = control_plane.get_mesh_graph().get_chip_ids(mesh_id);
        for (const auto& [_, chip_id] : chip_ids) {
            auto fabric_node_id = FabricNodeId(mesh_id, static_cast<std::uint32_t>(chip_id));
            const auto& z_direction_chans =
                control_plane.get_active_fabric_eth_channels_in_direction(fabric_node_id, RoutingDirection::Z);
            for (const auto& chan : z_direction_chans) {
                if (chan == 8 || chan == 9) {
                    z_channel_count++;
                    // Verify that get_eth_chan_direction returns Z for Z channels
                    EXPECT_EQ(
                        control_plane.get_eth_chan_direction(fabric_node_id, chan),
                        static_cast<eth_chan_directions>(eth_chan_directions::Z));
                }
            }
        }
    }
    // Verify that we found exactly 8 Z channels (channels 8 and 9, 2 chips per mesh, bidirectional = 8 total)
    EXPECT_EQ(z_channel_count, 8)
        << "Expected 8 Z channels (channels 8 and 9, 2 chips per mesh, bidirectional = 8 total)";
}

TEST(MultiHost, T3K2x2AssignZDirectionControlPlaneInit) {
    // A T3K split into 2 ranks of two N300 cards each.
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::N300_2x2);
    SKIP_UNLESS_WORLD_SIZE(2);
    const std::filesystem::path t3k_2x2_assign_z_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_2x2_assign_z_direction_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        t3k_2x2_assign_z_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    check_asic_mapping_against_golden("T3K2x2AssignZDirectionControlPlaneInit");
}

TEST(MultiHost, BHDualGalaxyFabricConfigMismatchAcrossRanksFatal) {
    const auto world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    if (*world_ctx->size() < 2) {
        GTEST_SKIP() << "Requires at least 2 ranks";
    }

    const auto my_rank = static_cast<int>(*world_ctx->rank());
    const auto fabric_config =
        my_rank % 2 == 0 ? tt::tt_fabric::FabricConfig::FABRIC_2D : tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y;

    // Use a torus-capable dual-galaxy graph so BOTH configs (FABRIC_2D and FABRIC_2D_TORUS_Y) are
    // individually valid and map cleanly; the only failure is then the cross-rank FabricConfig
    // mismatch, which must throw consistently on every rank. (The experimental MESH graph cannot
    // apply TORUS_Y and does not fit the mock physical topology, so ranks died at different points.)
    const std::filesystem::path dual_bh_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/dual_bh_galaxy_torus_xy_graph_descriptor.textproto";
    EXPECT_ANY_THROW({
        auto control_plane = make_control_plane(
            dual_bh_galaxy_mesh_graph_desc_path.string(),
            fabric_config,
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
        control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    });
}

// Non-uniform ENV guard: enable_fabric_vc2 (like enable_fabric_mesh_pass_through and the
// max_packet_payload_size override) is a process-wide knob selecting the per-VC buffer-slot table and channel
// buffer size. The launcher does not force it uniform, so a per-rank disagreement sizes the two ends of an
// inter-mesh channel differently and silently credit-stalls. The cross-rank parity check in
// ControlPlane::validate_fabric_config_compatibility must catch this and TT_FATAL consistently on every rank.
TEST(MultiHost, BHDualGalaxyNonUniformFabricEnvAcrossRanksFatal) {
    const auto world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    if (*world_ctx->size() < 2) {
        GTEST_SKIP() << "Requires at least 2 ranks";
    }

    const auto my_rank = static_cast<int>(*world_ctx->rank());

    // Same (valid) fabric config on every rank -- the only disagreement is the env knob below, so the
    // failure we observe is the env-parity guard and nothing else.
    const auto fabric_config = tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y;

    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const bool saved_vc2 = rtoptions.get_enable_fabric_vc2();
    // Even ranks enable VC2, odd ranks disable it -> non-uniform across the launch.
    rtoptions.set_enable_fabric_vc2(my_rank % 2 == 0);

    const std::filesystem::path dual_bh_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/dual_bh_galaxy_torus_xy_graph_descriptor.textproto";
    EXPECT_ANY_THROW({
        auto control_plane = make_control_plane(
            dual_bh_galaxy_mesh_graph_desc_path.string(),
            fabric_config,
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
        control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    });

    rtoptions.set_enable_fabric_vc2(saved_vc2);
}

// Companion to the VC2 test for the SECOND channel-geometry env knob, enable_fabric_mesh_pass_through (same
// mechanism and guard). Config is uniform so this env knob is the only disagreement.
TEST(MultiHost, BHDualGalaxyNonUniformMeshPassThroughAcrossRanksFatal) {
    const auto world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    if (*world_ctx->size() < 2) {
        GTEST_SKIP() << "Requires at least 2 ranks";
    }

    const auto my_rank = static_cast<int>(*world_ctx->rank());
    const auto fabric_config = tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y;

    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const bool saved_pass_through = rtoptions.get_enable_fabric_mesh_pass_through();
    // Even ranks enable mesh-pass-through, odd ranks disable it -> non-uniform across the launch.
    rtoptions.set_enable_fabric_mesh_pass_through(my_rank % 2 == 0);

    const std::filesystem::path dual_bh_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/dual_bh_galaxy_torus_xy_graph_descriptor.textproto";
    EXPECT_ANY_THROW({
        auto control_plane = make_control_plane(
            dual_bh_galaxy_mesh_graph_desc_path.string(),
            fabric_config,
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
        control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    });

    rtoptions.set_enable_fabric_mesh_pass_through(saved_pass_through);
}

// Same guard for TT_METAL_FABRIC_ETH_FEC_DECODER_BYPASS: the two ends of a link must agree on the FEC and resend
// policy, so a launch where ranks disagree must TT_FATAL consistently on every rank.
TEST(MultiHost, BHDualGalaxyNonUniformFecDecoderBypassAcrossRanksFatal) {
    const auto world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    if (*world_ctx->size() < 2) {
        GTEST_SKIP() << "Requires at least 2 ranks";
    }

    const auto my_rank = static_cast<int>(*world_ctx->rank());
    const auto fabric_config = tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y;

    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    const bool saved_bypass = rtoptions.get_fabric_eth_fec_decoder_bypass();
    // Even ranks enable the decoder bypass, odd ranks do not -> non-uniform across the launch.
    rtoptions.set_fabric_eth_fec_decoder_bypass(my_rank % 2 == 0);

    const std::filesystem::path dual_bh_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/dual_bh_galaxy_torus_xy_graph_descriptor.textproto";
    EXPECT_ANY_THROW({
        auto control_plane = make_control_plane(
            dual_bh_galaxy_mesh_graph_desc_path.string(),
            fabric_config,
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
        control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    });

    rtoptions.set_fabric_eth_fec_decoder_bypass(saved_bypass);
}

// Companion for the THIRD channel-geometry knob, the max_packet_payload_size override (same guard). Unlike
// the other two it is a FabricRouterConfig field (max_packet_payload_size_bytes), not an rtoptions flag, so
// the per-rank disagreement is injected via a different router config per rank. Config and env flags are
// uniform so the payload override is the only difference.
TEST(MultiHost, BHDualGalaxyNonUniformMaxPayloadAcrossRanksFatal) {
    const auto world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    if (*world_ctx->size() < 2) {
        GTEST_SKIP() << "Requires at least 2 ranks";
    }

    const auto my_rank = static_cast<int>(*world_ctx->rank());
    const auto fabric_config = tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y;

    // Even ranks override the payload size, odd ranks leave it at the default -> non-uniform across the launch.
    FabricRouterConfig router_config{};
    if (my_rank % 2 == 0) {
        router_config.max_packet_payload_size_bytes = 2048;
    }

    const std::filesystem::path dual_bh_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/dual_bh_galaxy_torus_xy_graph_descriptor.textproto";
    EXPECT_ANY_THROW({
        auto control_plane = make_control_plane(
            dual_bh_galaxy_mesh_graph_desc_path.string(),
            fabric_config,
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
            router_config);
        control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    });
}

// Fabric-config parity on the BIG single mesh: bh_qb_4x4 is one 4x4 (RING/RING, torus-XY-capable) mesh split
// across 2x2 = 4 host ranks, so EVERY rank owns mesh 0. The MGD declares NO per-mesh fabric_config, so the
// process-wide config each rank passes is what resolves (an MGD-declared config would win and force agreement,
// hiding the mismatch). Even ranks adopt FABRIC_2D, odd ranks FABRIC_2D_TORUS_XY -- both individually valid on
// a RING/RING mesh, so the ONLY failure is mesh 0 seeing two different configs across its ranks. The per-mesh
// config-agreement guard must TT_FATAL consistently on every rank.
TEST(MultiHost, BHQB4x4NonUniformFabricConfigAcrossRanksFatal) {
    const auto world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    if (*world_ctx->size() < 2) {
        GTEST_SKIP() << "Requires at least 2 ranks";
    }

    const auto my_rank = static_cast<int>(*world_ctx->rank());
    const auto fabric_config =
        my_rank % 2 == 0 ? tt::tt_fabric::FabricConfig::FABRIC_2D : tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY;

    const std::filesystem::path bh_qb_4x4_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/bh_qb_4x4_mesh_graph_descriptor.textproto";
    EXPECT_ANY_THROW({
        auto control_plane = make_control_plane(
            bh_qb_4x4_mesh_graph_desc_path.string(),
            fabric_config,
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
        control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    });
}
// Negative test: mesh 2 is a single (1x1) exit chip cabled to BOTH mesh 0 and mesh 1, and both boundaries are
// marked assign_z_direction. They both try to claim mesh 2's one Z lane; the losing boundary is Z-only (never
// falls back to NESW), so it resolves zero routers -> control-plane initialization must fail under STRICT.
// This exercises the assign_z conflict path. See t3k_assign_z_conflict_mesh_graph_descriptor.textproto.
TEST(MultiHost, T3KAssignZConflictStrictFatal) {
    const std::filesystem::path conflict_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_assign_z_conflict_mesh_graph_descriptor.textproto";
    EXPECT_ANY_THROW({
        auto control_plane = make_control_plane(
            conflict_mesh_graph_desc_path.string(),
            tt::tt_fabric::FabricConfig::FABRIC_2D,
            tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
        control_plane->configure_routing_tables_for_fabric_ethernet_channels();
    });
}

// Same conflict under a RELAXED policy (#56762): init succeeds and both boundaries resolve zero (logical-only).
TEST(MultiHost, T3KAssignZConflictLosingBoundaryResolvesZero) {
    // A T3K split into 4 ranks of one N300 card each.
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::N300);
    SKIP_UNLESS_WORLD_SIZE(4);
    const std::filesystem::path conflict_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/"
        "t3k_assign_z_conflict_relaxed_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        conflict_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    // Init succeeded and every declared mesh came up.
    EXPECT_EQ(control_plane->get_mesh_graph().get_mesh_ids().size(), 4u)
        << "assign_z conflict must no longer fatal control-plane init; all four meshes should initialize";

    const auto pairs_0_to_2 =
        control_plane->get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(MeshId{0}, MeshId{2});
    const auto pairs_1_to_2 =
        control_plane->get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(MeshId{1}, MeshId{2});

    // Mesh 2's single Z lane cannot serve both boundaries; on this mock neither claims it.
    EXPECT_TRUE(pairs_0_to_2.empty() && pairs_1_to_2.empty())
        << "Under mutual assign_z contention for a single Z lane both connections are expected to "
           "resolve zero (logical-only). Resolved 0->2: "
        << pairs_0_to_2.size() << ", 1->2: " << pairs_1_to_2.size();
}

// Three one-chip meshes chained 0 - 1 - 2 over plain N/E/S/W links, one rank per mesh. Each chip's ports toward its
// neighbour meshes must get routing planes even though every process sees a lone one-chip mesh.
TEST(MultiHost, BHGalaxy1x1MeshChainRoutingPlanes) {
    const auto world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    if (*world_ctx->size() != 3) {
        GTEST_SKIP() << "Requires 3 ranks, one per mesh";
    }
    // The mesh graph comes from the rank binding. The fabric config goes through the MetalContext, which marks the
    // Ethernet cores as fabric routers; routing planes are counted from those. RELAXED reliability counts the planes
    // in initialize_dynamic_routing_plane_counts; STRICT pre-fills them and would hide a miscount.
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();
    auto* control_plane = &tt::tt_metal::MetalContext::instance().get_control_plane();

    const auto local_mesh_ids = control_plane->get_local_mesh_id_bindings();
    ASSERT_EQ(local_mesh_ids.size(), 1u);
    const MeshId mesh_id = local_mesh_ids.front();
    const FabricNodeId local_node(mesh_id, 0);

    std::vector<MeshId> neighbours;
    if (*mesh_id > 0) {
        neighbours.push_back(MeshId{*mesh_id - 1});
    }
    if (*mesh_id < 2) {
        neighbours.push_back(MeshId{*mesh_id + 1});
    }
    std::set<RoutingDirection> directions;
    for (const MeshId neighbour : neighbours) {
        EXPECT_FALSE(
            control_plane->get_intermesh_exit_peer_fabric_node_id_pairs_between_meshes(mesh_id, neighbour).empty())
            << "mesh " << *mesh_id << " has no exit toward mesh " << *neighbour;
        const auto direction = control_plane->get_forwarding_direction(local_node, FabricNodeId(neighbour, 0));
        ASSERT_TRUE(direction.has_value()) << "mesh " << *mesh_id << " cannot route to mesh " << *neighbour;
        EXPECT_GT(control_plane->get_num_usable_routing_planes(local_node, *direction), 0u)
            << "mesh " << *mesh_id << " has no routing planes toward mesh " << *neighbour;
        directions.insert(*direction);
    }
    EXPECT_EQ(directions.size(), neighbours.size()) << "each neighbour mesh needs its own direction";
}

TEST(MultiHost, T3K2x2AssignZDirectionFabric2DSanity) {
    // A T3K split into 2 ranks of two N300 cards each.
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::N300_2x2);
    SKIP_UNLESS_WORLD_SIZE(2);
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();

    // Verify that MeshGraph correctly identifies mesh pairs that should use Z direction
    const auto& mesh_graph = control_plane.get_mesh_graph();
    EXPECT_TRUE(mesh_graph.should_assign_z_direction(MeshId{0}, MeshId{1}))
        << "Mesh 0 <-> Mesh 1 should use Z direction";
    EXPECT_TRUE(mesh_graph.should_assign_z_direction(MeshId{1}, MeshId{0}))
        << "Mesh 1 <-> Mesh 0 should use Z direction (bidirectional)";

    control_plane.print_routing_tables();

    // Test Z direction functionality
    // When assign_z_direction is set, routing_direction_to_eth_direction should return Z (not INVALID_DIRECTION)
    EXPECT_EQ(
        control_plane.routing_direction_to_eth_direction(RoutingDirection::Z),
        static_cast<eth_chan_directions>(eth_chan_directions::Z));

    // Verify get_forwarding_eth_chans_to_chip can handle Z direction for intermesh connections
    const auto& intermesh_connections = get_all_intermesh_connections(control_plane);
    EXPECT_EQ(intermesh_connections.size(), 8);  // 2x2 mesh, 4 chips per mesh, bidirectional = 8 total

    size_t z_direction_intermesh_count = 0;
    for (const auto& [src_node_id, dst_node_id] : intermesh_connections) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_TRUE(direction.has_value());

        // Verify that intermesh connections use Z direction when assign_z_direction is set
        if (direction == RoutingDirection::Z) {
            z_direction_intermesh_count++;
        }

        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, *direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());

        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id);
        EXPECT_TRUE(!eth_chans.empty());

        // Verify Z direction channels can be retrieved
        const auto& z_chans =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, RoutingDirection::Z);
        // For intermesh connections with assign_z_direction, Z channels should exist
        if (direction == RoutingDirection::Z) {
            EXPECT_TRUE(!z_chans.empty())
                << "Z direction channels should exist for intermesh connections with assign_z_direction";
            for (const auto& chan : z_chans) {
                bool is_valid_chan = (chan == 0 || chan == 1 || chan == 6 || chan == 7);
                EXPECT_TRUE(is_valid_chan) << "Unexpected Z direction channel: " << chan;
            }
        }
    }

    // Verify that all intermesh connections use Z direction (since assign_z_direction is set)
    EXPECT_EQ(z_direction_intermesh_count, intermesh_connections.size())
        << "All intermesh connections should use Z direction when assign_z_direction is set";

    // Verify Z direction channels are properly assigned for intermesh connections
    // Check if any fabric node has Z direction channels assigned for intermesh connections
    const auto& mesh_ids = control_plane.get_mesh_graph().get_mesh_ids();
    size_t z_channel_count = 0;
    for (const auto& mesh_id : mesh_ids) {
        const auto& chip_ids = control_plane.get_mesh_graph().get_chip_ids(mesh_id);
        for (const auto& [_, chip_id] : chip_ids) {
            auto fabric_node_id = FabricNodeId(mesh_id, static_cast<std::uint32_t>(chip_id));
            const auto& z_direction_chans =
                control_plane.get_active_fabric_eth_channels_in_direction(fabric_node_id, RoutingDirection::Z);
            z_channel_count += z_direction_chans.size();

            // Verify that get_eth_chan_direction returns INVALID_DIRECTION for Z channels
            for (const auto& chan : z_direction_chans) {
                bool is_valid_chan = (chan == 0 || chan == 1 || chan == 6 || chan == 7);
                EXPECT_TRUE(is_valid_chan) << "Unexpected Z direction channel: " << chan;
                EXPECT_EQ(
                    control_plane.get_eth_chan_direction(fabric_node_id, chan),
                    static_cast<eth_chan_directions>(eth_chan_directions::Z));
            }
        }
    }
    // Verify that we found Z channels for intermesh connections
    // For 2x2 T3K with 4 channels per connection, bidirectional, we expect Z channels
    EXPECT_GT(z_channel_count, 0) << "Expected Z channels for intermesh connections with assign_z_direction";
}

TEST(MultiHost, TestDual4x8ZDirectionFallbackControlPlaneInit) {
    // Dual 4x8 galaxies (SP4 bh-glx-d04u08, bh-glx-d05u08) - Z-only connections between them.
    // MGD has no assign_z_direction; fallback to Z when NESW runs out.
    if (!tt::tt_metal::MetalContext::instance().get_cluster().is_ubb_galaxy()) {
        GTEST_SKIP() << "Requires UBB galaxy (dual 4x8 cluster)";
    }
    if (*tt::tt_metal::MetalContext::instance().full_world_distributed_context().size() != 2) {
        GTEST_SKIP() << "Requires 2 ranks (dual 4x8)";
    }

    const std::filesystem::path dual_4x8_z_fallback_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_4x8_z_fallback_mesh_graph_descriptor.textproto";
    auto control_plane = make_control_plane(
        dual_4x8_z_fallback_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    EXPECT_FALSE(control_plane->get_mesh_graph().should_assign_z_direction(MeshId{0}, MeshId{1}));

    const auto& intermesh_connections = get_all_intermesh_connections(*control_plane);
    EXPECT_GT(intermesh_connections.size(), 0);

    size_t z_count = 0;
    for (const auto& [src, dst] : intermesh_connections) {
        auto dir = control_plane->get_forwarding_direction(src, dst);
        EXPECT_TRUE(dir.has_value());
        if (dir == RoutingDirection::Z) {
            z_count++;
        }
    }
    EXPECT_GT(z_count, 0) << "Expected Z-direction fallback (physical links are Z-only)";
}

TEST(MultiHost, TestBHBlitzPipelineControlPlaneInit) {
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::BLACKHOLE_GALAXY);
    const std::filesystem::path bh_blitz_pipeline_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/bh_glx_split_4x2.textproto";
    auto control_plane = make_control_plane(
        bh_blitz_pipeline_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    // Use the true MPI_COMM_WORLD rank. full_world_distributed_context() is misleadingly named and
    // actually returns the sub-context communicator post MPI_Comm_split (see metal_context.hpp TODO).
    const auto world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    const int my_rank = static_cast<int>(*world_ctx->rank());
    const auto local_mesh_ids = control_plane->get_local_mesh_id_bindings();
    ASSERT_EQ(local_mesh_ids.size(), 1u)
        << "bh_glx_split_4x2: one mesh_instance per MPI rank (each mesh host_topology dims [1,1])";
    EXPECT_EQ(static_cast<unsigned int>(my_rank), *local_mesh_ids[0])
        << "MPI world rank must equal mesh_id (rank_bindings / discovery alignment for Blitz pipeline)";

    check_asic_mapping_against_golden("TestBHBlitzPipelineControlPlaneInit");
}

TEST(MultiHost, TestBlitzSuperpodAutoMapperControlPlaneInit) {
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::BLACKHOLE_GALAXY);
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    std::filesystem::path blitz_superpod_mesh_graph_desc_path =
        std::filesystem::path(rtoptions.get_root_dir()) /
        "tests/tt_metal/tt_fabric/custom_mesh_descriptors/"
        "fabric_cpu_only_blitz_superpod_mesh_graph_descriptor.textproto";
    if (rtoptions.is_custom_fabric_mesh_graph_desc_path_specified()) {
        blitz_superpod_mesh_graph_desc_path = rtoptions.get_custom_fabric_mesh_graph_desc_path();
    }

    const bool variation_run = std::getenv("TT_METAL_BLITZ_SUPERPOD_VARIATION") != nullptr;

    auto control_plane = make_control_plane(
        blitz_superpod_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);

    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    const auto world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    const int my_rank = static_cast<int>(*world_ctx->rank());
    const auto local_mesh_ids = control_plane->get_local_mesh_id_bindings();
    ASSERT_EQ(local_mesh_ids.size(), 1u) << "Blitz superpod: one mesh per MPI rank";

    if (!variation_run) {
        EXPECT_EQ(static_cast<unsigned int>(my_rank), *local_mesh_ids[0])
            << "MPI world rank must equal mesh_id for Blitz decode pipeline (64 stages)";
        check_asic_mapping_against_golden("TestBlitzSuperpodAutoMapperControlPlaneInit");
    }
}

TEST(MultiHost, TestBHBlitzPipelineFabric2DSanity) {
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::BLACKHOLE_GALAXY);
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    // Validate control plane apis
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& intermesh_connections = get_all_intermesh_connections(control_plane);
    EXPECT_GT(intermesh_connections.size(), 0);
    for (const auto& [src_node_id, dst_node_id] : intermesh_connections) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_TRUE(direction.has_value());
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, *direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id);
        EXPECT_TRUE(!eth_chans.empty());
    }
}
TEST(MultiHost, TestTriplePod32x4QuadBHGalaxyControlPlaneInit) {
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::BLACKHOLE_GALAXY);
    const std::filesystem::path triple_pod_32x4_quad_bh_galaxy_mesh_graph_desc_path =
        std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
        "tt_metal/fabric/mesh_graph_descriptors/triple_pod_32x4_quad_bh_galaxy_torus_xy_graph_descriptor.textproto";

    auto control_plane = make_control_plane(
        triple_pod_32x4_quad_bh_galaxy_mesh_graph_desc_path.string(),
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    control_plane->configure_routing_tables_for_fabric_ethernet_channels();

    expect_galaxy_corner_folding_check(*control_plane);

    check_asic_mapping_against_golden("TestTriplePod32x4QuadBHGalaxyControlPlaneInit");
}

TEST(MultiHost, TestTriplePod32x4QuadBHGalaxyFabric2DSanity) {
    SKIP_UNLESS_CLUSTER_TYPE(ClusterType::BLACKHOLE_GALAXY);
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    // Validate control plane apis
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& intermesh_connections = get_all_intermesh_connections(control_plane);
    EXPECT_GT(intermesh_connections.size(), 0);
    for (const auto& [src_node_id, dst_node_id] : intermesh_connections) {
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_TRUE(direction.has_value());
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, *direction);
        EXPECT_TRUE(!eth_chans_by_direction.empty());
        const auto& eth_chans = control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id);
        EXPECT_TRUE(!eth_chans.empty());
    }
}
// Llama 8b decode pod MGD (tt-blaze #46935): M0 [1,8] + M1 [4,8] hosts on dual 4x16 meshes.
// Run with llama_8b_1x2_pod_mesh_graph_descriptor.textproto on single-pod mocks (4 MPI ranks).
TEST(MultiHost, TestLlama8b1x2PodControlPlaneInit) {
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    if (cluster.get_cluster_type() != tt::tt_metal::ClusterType::BLACKHOLE_GALAXY && !cluster.is_ubb_galaxy()) {
        GTEST_SKIP() << "Requires Blackhole Galaxy mock (single-pod llama 8b decode pod MGDs)";
    }

    // Use the config the pod MGD declares (RING dim -> FABRIC_2D_TORUS_Y) so it matches the
    // ControlPlaneFixture layout/corner checks sharing this tt-run process (no set-once fabric-config clash).
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_router_tests::fabric_config_for_active_mgd(),
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto& topology_mapper = control_plane.get_topology_mapper();
    const auto mpi_rank = *tt::tt_metal::MetalContext::instance().full_world_distributed_context().rank();

    const auto mesh_ids = mesh_graph.get_mesh_ids();
    ASSERT_EQ(mesh_ids.size(), 2u) << "Llama 8b pod MGD must define exactly two 4x16 decode meshes (M0 + M1)";
    for (const MeshId mesh_id : mesh_ids) {
        EXPECT_EQ(mesh_graph.get_mesh_shape(mesh_id), MeshShape(4, 16))
            << "mesh " << *mesh_id << " device topology must be 4x16 RING+LINE";
    }
    EXPECT_EQ(mesh_graph.get_host_ranks(MeshId{0}).shape(), MeshShape(1, 8))
        << "M0 host_topology must be [1,8] (8 hosts along the 16-col axis)";
    EXPECT_EQ(mesh_graph.get_host_ranks(MeshId{1}).shape(), MeshShape(4, 8))
        << "M1 host_topology must be [4,8] for llama 8b 1x2 pod";
    EXPECT_EQ(mesh_graph.get_host_ranks(MeshId{0}).size(), 8u);
    EXPECT_EQ(mesh_graph.get_host_ranks(MeshId{1}).size(), 32u);

    expect_mesh_graph_host_topology_matches_runtime(control_plane);

    size_t m0_to_m1_links = 0;
    for (const auto& [src_node_id, dst_node_id] : get_all_intermesh_connections(control_plane)) {
        if (src_node_id.mesh_id == MeshId{0} && dst_node_id.mesh_id == MeshId{1}) {
            ++m0_to_m1_links;
        }
    }
    EXPECT_EQ(m0_to_m1_links, 8u) << "M0<->M1 intermesh must have exactly 8 links (MGD channels count)";

    for (const MeshId mesh_id : control_plane.get_local_mesh_id_bindings()) {
        std::set<std::string> hostnames;
        std::set<uint32_t> trays;
        for (const auto& coord : control_plane.get_coord_range(mesh_id, MeshScope::LOCAL)) {
            const auto chip_id = mesh_graph.coordinate_to_chip(mesh_id, coord);
            const FabricNodeId fabric_node_id(mesh_id, chip_id);
            hostnames.insert(topology_mapper.get_hostname_for_fabric_node_id(fabric_node_id));
            trays.insert(*topology_mapper.get_tray_id_for_fabric_node_id(fabric_node_id));
        }
        if (hostnames.empty()) {
            continue;
        }

        std::string host_str;
        for (const std::string& host : hostnames) {
            if (!host_str.empty()) {
                host_str += ',';
            }
            host_str += host;
        }
        std::string tray_str;
        for (uint32_t tray : trays) {
            if (!tray_str.empty()) {
                tray_str += ',';
            }
            tray_str += std::to_string(tray);
        }

        EXPECT_EQ(hostnames.size(), 1u) << "rank=" << mpi_rank << " mesh=" << *mesh_id
                                        << " local chips must sit on exactly one host; hosts={" << host_str << "}";

        if (mesh_id == MeshId{0}) {
            EXPECT_EQ(trays.size(), 2u) << "rank=" << mpi_rank << " mesh=" << *mesh_id << " local trays={" << tray_str
                                        << "} expected exactly 2 trays on that host";
        } else if (mesh_id == MeshId{1}) {
            EXPECT_EQ(trays.size(), 1u) << "rank=" << mpi_rank << " mesh=" << *mesh_id << " local trays={" << tray_str
                                        << "} expected exactly 1 tray on that host";
        }
    }

    const auto& intermesh_connections = get_all_intermesh_connections(control_plane);
    EXPECT_GT(intermesh_connections.size(), 0u) << "M0<->M1 intermesh links must be mapped";
    for (const auto& [src_node_id, dst_node_id] : intermesh_connections) {
        EXPECT_NE(src_node_id.mesh_id, dst_node_id.mesh_id) << "Intermesh edge must cross mesh boundary";
        const auto& direction = control_plane.get_forwarding_direction(src_node_id, dst_node_id);
        EXPECT_TRUE(direction.has_value());
        const auto& eth_chans_by_direction =
            control_plane.get_forwarding_eth_chans_to_chip(src_node_id, dst_node_id, *direction);
        EXPECT_FALSE(eth_chans_by_direction.empty());
    }
}

// Llama 8b decode pod MGD (tt-blaze #46935): M0 [1,8] + M1 [2,16] hosts on dual 4x16 meshes.
// Run with llama_8b_2x1_pod_mesh_graph_descriptor.textproto on single-pod mocks (4 MPI ranks).
TEST(MultiHost, TestLlama8b2x1PodControlPlaneInit) {
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    if (cluster.get_cluster_type() != tt::tt_metal::ClusterType::BLACKHOLE_GALAXY && !cluster.is_ubb_galaxy()) {
        GTEST_SKIP() << "Requires Blackhole Galaxy mock (single-pod llama 8b decode pod MGDs)";
    }

    // Use the config the pod MGD declares (RING dim -> FABRIC_2D_TORUS_Y) so it matches the
    // ControlPlaneFixture layout/corner checks sharing this tt-run process (no set-once fabric-config clash).
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        fabric_router_tests::fabric_config_for_active_mgd(),
        tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto& topology_mapper = control_plane.get_topology_mapper();
    const auto mpi_rank = *tt::tt_metal::MetalContext::instance().full_world_distributed_context().rank();

    const auto mesh_ids = mesh_graph.get_mesh_ids();
    ASSERT_EQ(mesh_ids.size(), 2u) << "Llama 8b pod MGD must define exactly two 4x16 decode meshes (M0 + M1)";
    for (const MeshId mesh_id : mesh_ids) {
        EXPECT_EQ(mesh_graph.get_mesh_shape(mesh_id), MeshShape(4, 16))
            << "mesh " << *mesh_id << " device topology must be 4x16 RING+LINE";
    }
    EXPECT_EQ(mesh_graph.get_host_ranks(MeshId{0}).shape(), MeshShape(1, 8))
        << "M0 host_topology must be [1,8] (8 hosts along the 16-col axis)";
    EXPECT_EQ(mesh_graph.get_host_ranks(MeshId{1}).shape(), MeshShape(2, 16))
        << "M1 host_topology must be [2,16] for llama 8b 2x1 pod";
    EXPECT_EQ(mesh_graph.get_host_ranks(MeshId{0}).size(), 8u);
    EXPECT_EQ(mesh_graph.get_host_ranks(MeshId{1}).size(), 32u);

    expect_mesh_graph_host_topology_matches_runtime(control_plane);

    for (const MeshId mesh_id : control_plane.get_local_mesh_id_bindings()) {
        std::set<std::string> hostnames;
        std::set<uint32_t> trays;
        for (const auto& coord : control_plane.get_coord_range(mesh_id, MeshScope::LOCAL)) {
            const auto chip_id = mesh_graph.coordinate_to_chip(mesh_id, coord);
            const FabricNodeId fabric_node_id(mesh_id, chip_id);
            hostnames.insert(topology_mapper.get_hostname_for_fabric_node_id(fabric_node_id));
            trays.insert(*topology_mapper.get_tray_id_for_fabric_node_id(fabric_node_id));
        }
        if (hostnames.empty()) {
            continue;
        }

        std::string host_str;
        for (const std::string& host : hostnames) {
            if (!host_str.empty()) {
                host_str += ',';
            }
            host_str += host;
        }
        std::string tray_str;
        for (uint32_t tray : trays) {
            if (!tray_str.empty()) {
                tray_str += ',';
            }
            tray_str += std::to_string(tray);
        }

        EXPECT_EQ(hostnames.size(), 1u) << "rank=" << mpi_rank << " mesh=" << *mesh_id
                                        << " local chips must sit on exactly one host; hosts={" << host_str << "}";

        if (mesh_id == MeshId{0}) {
            EXPECT_EQ(trays.size(), 2u) << "rank=" << mpi_rank << " mesh=" << *mesh_id << " local trays={" << tray_str
                                        << "} expected exactly 2 trays on that host";
        } else if (mesh_id == MeshId{1}) {
            EXPECT_EQ(trays.size(), 1u) << "rank=" << mpi_rank << " mesh=" << *mesh_id << " local trays={" << tray_str
                                        << "} expected exactly 1 tray on that host";
        }
    }
}

// MetalContext::initialize pins UMD's remote-transfer cores to these channels. Every chosen MMIO chip must be one of
// this host's fabric chips, and every chosen channel must link directly to one of that MMIO chip's own remote
// (non-MMIO) chips on this host, never to another MMIO chip or off-host. Every local MMIO chip with such a remote chip
// must get exactly one channel per remote chip (the dispatch link).
void expect_remote_transfer_dispatch_channels_valid(std::optional<size_t> expected_num_mmio_chips = std::nullopt) {
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto dispatch_chans = get_remote_transfer_dispatch_channels(control_plane, cluster);

    std::set<ChipId> local_fabric_chips;
    for (const auto& [fabric_node, physical_chip] :
         control_plane.get_topology_mapper().get_local_logical_mesh_chip_id_to_physical_chip_id_mapping()) {
        local_fabric_chips.insert(physical_chip);
    }
    const auto mmio_chips = cluster.mmio_chip_ids();
    const auto& eth_connections = cluster.get_ethernet_connections();

    // The remote chips each local MMIO chip reaches over a direct, on-host link.
    std::map<ChipId, std::set<ChipId>> direct_remote_chips;
    for (const auto mmio_chip : mmio_chips) {
        const auto chip_links = eth_connections.find(mmio_chip);
        if (!local_fabric_chips.contains(mmio_chip) || chip_links == eth_connections.end()) {
            continue;
        }
        const auto& controlled = cluster.get_devices_controlled_by_mmio_device(mmio_chip);
        for (const auto& [chan, peer] : chip_links->second) {
            const ChipId peer_chip = std::get<0>(peer);
            if (peer_chip != mmio_chip && !mmio_chips.contains(peer_chip) && controlled.contains(peer_chip) &&
                local_fabric_chips.contains(peer_chip)) {
                direct_remote_chips[mmio_chip].insert(peer_chip);
            }
        }
    }

    if (expected_num_mmio_chips.has_value()) {
        EXPECT_EQ(dispatch_chans.size(), *expected_num_mmio_chips);
    }
    EXPECT_EQ(dispatch_chans.size(), direct_remote_chips.size());
    for (const auto& [mmio_chip, remote_chips] : direct_remote_chips) {
        const auto chosen = dispatch_chans.find(mmio_chip);
        ASSERT_NE(chosen, dispatch_chans.end()) << "MMIO chip " << mmio_chip << " has remote chips but no channel";
        EXPECT_EQ(chosen->second.size(), remote_chips.size())
            << "MMIO chip " << mmio_chip << ": expected one dispatch channel per directly connected remote chip";
    }
    for (const auto& [mmio_chip, chans] : dispatch_chans) {
        EXPECT_TRUE(mmio_chips.contains(mmio_chip)) << "chip " << mmio_chip << " is not an MMIO chip";
        EXPECT_TRUE(local_fabric_chips.contains(mmio_chip)) << "chip " << mmio_chip << " is not in this host's mesh";
        const auto chip_links = eth_connections.find(mmio_chip);
        ASSERT_NE(chip_links, eth_connections.end());
        const auto& remote_chips = direct_remote_chips[mmio_chip];
        for (const auto chan : chans) {
            const auto link = chip_links->second.find(chan);
            ASSERT_NE(link, chip_links->second.end())
                << "MMIO chip " << mmio_chip << " channel " << +chan << " has no on-host link";
            EXPECT_TRUE(remote_chips.contains(std::get<0>(link->second)))
                << "MMIO chip " << mmio_chip << " channel " << +chan << " leads to chip " << std::get<0>(link->second)
                << ", which is not one of its directly connected remote chips";
        }
    }
}

TEST(MultiHost, TestDual2x4RemoteTransferDispatchChannels) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type() != tt::tt_metal::ClusterType::T3K) {
        log_info(tt::LogTest, "This test is only for T3K");
        GTEST_SKIP();
    }
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    // Each host is a full T3K: 4 MMIO chips, each with one remote chip.
    expect_remote_transfer_dispatch_channels_valid(4);
}

TEST(MultiHost, TestSplit2x2RemoteTransferDispatchChannels) {
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    expect_remote_transfer_dispatch_channels_valid();
}

TEST(MultiHost, TestBigMesh2x4RemoteTransferDispatchChannels) {
    tt::tt_metal::MetalContext::instance().set_fabric_config(
        tt::tt_fabric::FabricConfig::FABRIC_2D, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
    tt::tt_metal::MetalContext::instance().initialize_fabric_config();

    expect_remote_transfer_dispatch_channels_valid();
}

}  // namespace tt::tt_fabric::multi_host_tests
