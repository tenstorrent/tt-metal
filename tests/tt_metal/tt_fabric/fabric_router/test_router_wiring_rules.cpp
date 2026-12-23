// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <enchantum/enchantum.hpp>
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"
#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <hostdevcommon/fabric_common.h>

namespace tt::tt_fabric {

// RouterVcShape family counts and flat-layout boundaries.

class RouterWiringRulesTest : public ::testing::Test {};

namespace {

// One chip, named by the only fact that distinguishes the families here: what its Z port is for.
// Every cardinal is an ordinary same-mesh edge, so the router's own capability and the chip's
// Z-port role are both read back off the set rather than passed beside it.
PerDirectionCapabilities chip_with_z(std::optional<EdgeCapability> z_capability) {
    PerDirectionCapabilities caps;
    for (const auto direction : {RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W}) {
        caps.at(direction) = EdgeCapability::INTRAMESH_CARDINAL;
    }
    caps.at(RoutingDirection::Z) = z_capability;
    return caps;
}

}  // namespace

// ============ Non-express mesh / 1D ============

TEST_F(RouterWiringRulesTest, NonExpress2D_VC0OnlyLayout) {
    const auto shape =
        router_vc_shape(Topology::Mesh, RoutingDirection::N, chip_with_z(std::nullopt), ExpressAxis::NONE, nullptr);
    EXPECT_EQ(shape.num_vcs, 1);
    EXPECT_EQ(shape.sender_counts[0], 4);
    EXPECT_EQ(shape.sender_counts[1], 0);
    EXPECT_EQ(shape.flat_sender_id(0, 3), 3);
}

TEST_F(RouterWiringRulesTest, Linear_VC0OnlyLayout) {
    const auto shape =
        router_vc_shape(Topology::Linear, RoutingDirection::N, chip_with_z(std::nullopt), ExpressAxis::NONE, nullptr);

    EXPECT_EQ(shape.num_vcs, 1);
    EXPECT_EQ(shape.sender_counts[0], 2);
    EXPECT_EQ(shape.sender_counts[1], 0);
    EXPECT_EQ(shape.flat_sender_id(0, 1), 1);
}

TEST_F(RouterWiringRulesTest, BuilderOwnership_TensixTakesVC0Only) {
    EXPECT_EQ(builder_type_for_vc(0, /*downstream_is_tensix_builder=*/true), BuilderType::TENSIX);
    EXPECT_EQ(builder_type_for_vc(1, true), BuilderType::ERISC);
    EXPECT_EQ(builder_type_for_vc(2, true), BuilderType::ERISC);
    EXPECT_EQ(builder_type_for_vc(0, false), BuilderType::ERISC);
}

// ============ VC1 on ordinary mesh routers (intermesh config) ============

TEST_F(RouterWiringRulesTest, MeshRouter_IntermeshVC1Layout) {
    // Any intermesh mode enables VC1; the mode does not change the channel layout.
    for (const auto& config :
         {IntermeshVCConfig::edge_only(),
          IntermeshVCConfig::full_mesh(),
          IntermeshVCConfig::full_mesh_with_pass_through()}) {
        const auto shape =
            router_vc_shape(Topology::Mesh, RoutingDirection::N, chip_with_z(std::nullopt), ExpressAxis::NONE, &config);

        EXPECT_EQ(shape.num_vcs, 2);
        EXPECT_EQ(shape.sender_counts[1], 3) << "3 cardinal producers, no extra-port slot";
        EXPECT_EQ(shape.sender_counts[2], 0);
        EXPECT_EQ(shape.flat_sender_id(1, 0), 4);
        EXPECT_EQ(shape.flat_sender_id(1, 2), 6);
    }
}

TEST_F(RouterWiringRulesTest, BoundaryChipMeshRouter_VC1HasExtraFromBoundarySlot) {
    // On a chip whose extra port is an intermesh boundary, VC1 widens by the from-boundary slot.
    auto config = IntermeshVCConfig::full_mesh();
    const auto shape = router_vc_shape(
        Topology::Mesh, RoutingDirection::N, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &config);

    EXPECT_EQ(shape.num_vcs, 2);
    EXPECT_EQ(shape.sender_counts[1], 4) << "3 cardinals + the from-boundary producer";
    EXPECT_EQ(shape.flat_sender_id(1, 0), 4);
    EXPECT_EQ(shape.flat_sender_id(1, 3), 7);
}

// ============ The intermesh boundary router ============

TEST_F(RouterWiringRulesTest, IntermeshBoundaryRouter_CompleteLayout) {
    auto config = IntermeshVCConfig::full_mesh();
    const auto shape = router_vc_shape(
        Topology::Mesh, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &config);

    EXPECT_EQ(shape.num_vcs, 2);

    // VC0: worker + one slot per wired mesh producer.
    EXPECT_EQ(shape.sender_counts[0], 5);
    for (uint32_t i = 0; i < 5; ++i) {
        EXPECT_EQ(shape.flat_sender_id(0, i), i);
    }

    // VC1: the four-wide from-boundary fanout, starting after the five-wide VC0.
    EXPECT_EQ(shape.sender_counts[1], 4);
    for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(shape.flat_sender_id(1, i), 5 + i);
    }

    // One receiver per VC, in VC order.
    EXPECT_EQ(shape.flat_receiver_id(0, 0), 0);
    EXPECT_EQ(shape.flat_receiver_id(1, 0), 1);

    // The flat sender enumeration is VC0 then VC1 with no gaps: 0..8.
    uint32_t expected = 0;
    for (uint32_t vc = 0; vc < shape.num_vcs; ++vc) {
        for (uint32_t ch = 0; ch < shape.sender_counts[vc]; ++ch) {
            EXPECT_EQ(shape.flat_sender_id(vc, ch), expected++);
        }
    }
    EXPECT_EQ(expected, 9);
}

// ============ The inter-domain router on Z ============

namespace {

// An inter-domain fabric with one mesh per domain: VC2 forwards over the domain, no VC1, no intermesh_vc_disabled.
IntermeshVCConfig inter_domain_config() {
    IntermeshVCConfig config;
    config.requires_vc2 = true;
    config.vc2_forwards = true;
    return config;
}

}  // namespace

TEST_F(RouterWiringRulesTest, InterDomainZRouter_BuildsWithoutVC1) {
    // Every cardinal sends into it, as into the intermesh boundary, but it lands on VC2: no VC1 precondition.
    const auto config = inter_domain_config();
    const auto chip = chip_with_z(EdgeCapability::INTERDOMAIN);
    EXPECT_EQ(z_role_of(chip), ZPortRole::BOUNDARY);
    const auto shape = router_vc_shape(Topology::Mesh, RoutingDirection::Z, chip, ExpressAxis::NONE, &config);

    EXPECT_EQ(shape.num_vcs, 3);
    EXPECT_EQ(shape.sender_counts[0], boundary_vc0_sender_count()) << "the worker and every cardinal";
    EXPECT_EQ(shape.sender_counts[1], 0u);
    EXPECT_EQ(shape.sender_counts[2], boundary_vc0_sender_count() - 1) << "the forwarding VC2 width";
    EXPECT_EQ(shape.receiver_counts[0], 1u);
    EXPECT_EQ(shape.receiver_counts[1], 0u);
    EXPECT_EQ(shape.receiver_counts[2], 1u) << "it lands the peer domain's traffic";
    // a cardinal producer's slot on it is the one the graph and the kernel compute
    for (const auto producer :
         {eth_chan_directions::EAST,
          eth_chan_directions::WEST,
          eth_chan_directions::NORTH,
          eth_chan_directions::SOUTH}) {
        EXPECT_LT(
            builder::get_downstream_sender_channel_for_vc(true, 0, producer, eth_chan_directions::Z),
            shape.sender_counts[0]);
    }

    // the same router as an intermesh boundary can't be built without VC1
    EXPECT_ANY_THROW((void)router_vc_shape(
        Topology::Mesh, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &config));
}

TEST_F(RouterWiringRulesTest, InterDomainZRouter_TorusAndHostRdma) {
    auto config = inter_domain_config();
    config.requires_host_rdma = true;
    const auto shape = router_vc_shape(
        Topology::Torus, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERDOMAIN), ExpressAxis::NONE, &config);
    EXPECT_EQ(shape.sender_counts[0], boundary_vc0_sender_count() + 1);
    EXPECT_EQ(shape.host_rdma_channel, boundary_vc0_sender_count());
    EXPECT_EQ(shape.sender_counts[2], boundary_vc0_sender_count() - 1);
}

TEST_F(RouterWiringRulesTest, InterDomainZRouter_WithVC1MatchesBoundarySenders) {
    // A multi-mesh domain (VC1) already built its Z inter-domain router as the boundary family: the senders don't move.
    auto config = IntermeshVCConfig::full_mesh();
    config.requires_vc2 = true;
    config.vc2_forwards = true;
    const auto inter_domain = router_vc_shape(
        Topology::Mesh, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERDOMAIN), ExpressAxis::NONE, &config);
    const auto boundary = router_vc_shape(
        Topology::Mesh, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &config);
    EXPECT_EQ(inter_domain.sender_counts, boundary.sender_counts);
    EXPECT_EQ(inter_domain.receiver_counts[2], 1u);
    EXPECT_EQ(boundary.receiver_counts[2], 0u);
}

TEST_F(RouterWiringRulesTest, InterDomainZRouter_ChipMatesKeepTheBoundaryShape) {
    // The chip's other routers see its Z as a boundary either way, so their shapes and turns don't depend on which
    const auto config = inter_domain_config();
    for (const auto facing : {RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W}) {
        const auto inter_domain = router_vc_shape(
            Topology::Mesh, facing, chip_with_z(EdgeCapability::INTERDOMAIN), ExpressAxis::NONE, &config);
        const auto boundary =
            router_vc_shape(Topology::Mesh, facing, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &config);
        EXPECT_EQ(inter_domain.sender_counts, boundary.sender_counts) << enchantum::to_string(facing);
        EXPECT_EQ(inter_domain.receiver_counts, boundary.receiver_counts) << enchantum::to_string(facing);
        const auto turns = turn_set_for_router(
            Topology::Mesh, facing, chip_with_z(EdgeCapability::INTERDOMAIN), ExpressAxis::NONE, &config);
        const auto boundary_turns = turn_set_for_router(
            Topology::Mesh, facing, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &config);
        for (size_t vc = 0; vc < turns.size(); ++vc) {
            ASSERT_EQ(turns[vc].size(), boundary_turns[vc].size()) << enchantum::to_string(facing) << " vc" << vc;
            for (size_t i = 0; i < turns[vc].size(); ++i) {
                EXPECT_EQ(turns[vc][i].target_direction, boundary_turns[vc][i].target_direction);
            }
        }
    }
    // and the Z router itself turns nothing on its own: its landings are the graph's VC2 wiring
    const auto own = turn_set_for_router(
        Topology::Mesh, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERDOMAIN), ExpressAxis::NONE, &config);
    for (const auto& vc : own) {
        EXPECT_TRUE(vc.empty());
    }
}

// ============ Express ============

TEST_F(RouterWiringRulesTest, ExpressMesh_WidenedVC0AndVC1Base) {
    // Express widens VC0 to the family max (worker + 3 cardinals + the chord slot) and VC1 to
    // the four wired producers; VC1 senders are laid out after the five-wide VC0, not the 2D
    // mesh constant -- otherwise VC1 sender 0 would alias VC0's express channel at flat index 4.
    // The family is the same width whichever axis the chords run along.
    auto config = IntermeshVCConfig::full_mesh();
    for (const auto express_axis : {ExpressAxis::Y, ExpressAxis::X}) {
        const auto shape =
            router_vc_shape(Topology::Torus, RoutingDirection::N, chip_with_z(std::nullopt), express_axis, &config);

        EXPECT_EQ(shape.num_vcs, 2) << enchantum::to_string(express_axis);
        EXPECT_EQ(shape.sender_counts[0], 5) << enchantum::to_string(express_axis);
        EXPECT_EQ(shape.sender_counts[1], 4) << enchantum::to_string(express_axis);
        EXPECT_EQ(shape.flat_sender_id(1, 0), 5) << enchantum::to_string(express_axis);
        EXPECT_EQ(shape.flat_sender_id(1, 3), 8) << enchantum::to_string(express_axis);
    }
}

TEST_F(RouterWiringRulesTest, VC2FlatLayoutByRouterFamily) {
    struct Case {
        Topology topology;
        RoutingDirection facing;
        std::optional<EdgeCapability> z_capability;
        ExpressAxis express_axis;
        uint32_t expected_sender;
        bool has_receiver;
    };
    const std::vector<Case> cases = {
        {Topology::Torus, RoutingDirection::N, std::nullopt, ExpressAxis::Y, 9, true},
        {Topology::Torus, RoutingDirection::N, std::nullopt, ExpressAxis::X, 9, true},
        {Topology::Mesh, RoutingDirection::N, std::nullopt, ExpressAxis::NONE, 7, true},
        {Topology::Mesh, RoutingDirection::N, EdgeCapability::INTERMESH, ExpressAxis::NONE, 8, true},
        {Topology::Mesh, RoutingDirection::Z, EdgeCapability::INTERMESH, ExpressAxis::NONE, 9, false},
    };

    auto config = IntermeshVCConfig::full_mesh();
    config.requires_vc2 = true;
    for (const auto& test : cases) {
        const auto shape =
            router_vc_shape(test.topology, test.facing, chip_with_z(test.z_capability), test.express_axis, &config);
        EXPECT_EQ(shape.num_vcs, 3);
        EXPECT_EQ(shape.sender_counts[2], 1);
        EXPECT_EQ(shape.flat_sender_id(2, 0), test.expected_sender);
        EXPECT_EQ(shape.receiver_counts[2], test.has_receiver ? 1u : 0u);
        if (test.has_receiver) {
            EXPECT_EQ(shape.flat_receiver_id(2, 0), 2);
        } else {
            EXPECT_THROW((void)shape.flat_receiver_id(2, 0), std::exception);
        }
    }
}

// ============ IntermeshVCConfig factories ============

TEST_F(RouterWiringRulesTest, IntermeshVCConfig_FactoryFlags) {
    struct Expected {
        bool vc1, full_mesh, pass_through;
    };
    const std::vector<std::pair<IntermeshVCConfig, Expected>> cases = {
        {IntermeshVCConfig::disabled(), {false, false, false}},
        {IntermeshVCConfig::edge_only(), {true, false, false}},
        {IntermeshVCConfig::full_mesh(), {true, true, false}},
        {IntermeshVCConfig::full_mesh_with_pass_through(), {true, true, true}},
        {IntermeshVCConfig{}, {false, false, false}},  // default-constructed is DISABLED
    };

    for (const auto& [config, expected] : cases) {
        EXPECT_EQ(config.requires_vc1, expected.vc1) << "mode " << enchantum::to_string(config.mode);
        EXPECT_EQ(config.requires_vc1_full_mesh, expected.full_mesh) << "mode " << enchantum::to_string(config.mode);
        EXPECT_EQ(config.requires_vc1_mesh_pass_through, expected.pass_through)
            << "mode " << enchantum::to_string(config.mode);
    }
}

// ============ Invalid queries ============

TEST_F(RouterWiringRulesTest, InvalidQueries_Throw) {
    const auto mesh =
        router_vc_shape(Topology::Mesh, RoutingDirection::N, chip_with_z(std::nullopt), ExpressAxis::NONE, nullptr);
    EXPECT_THROW((void)mesh.flat_sender_id(5, 0), std::exception);
    EXPECT_THROW((void)mesh.flat_sender_id(0, 10), std::exception);

    auto config = IntermeshVCConfig::full_mesh();
    const auto boundary = router_vc_shape(
        Topology::Mesh, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &config);
    EXPECT_THROW((void)boundary.flat_receiver_id(1, 5), std::exception);
}

}  // namespace tt::tt_fabric
