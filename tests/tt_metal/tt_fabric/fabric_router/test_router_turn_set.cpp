// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <enchantum/enchantum.hpp>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"

using namespace tt::tt_fabric;

// Family-level snapshots for turn_set_for_router. Primitive wiring policy is covered separately in
// test_express_connection_wiring.cpp.

namespace {

// The two VC configurations the turn-set derivation consumes, spelled as configs rather than
// booleans -- the same objects the shape derivation takes.
const IntermeshVCConfig k_full_mesh = IntermeshVCConfig::full_mesh();
const IntermeshVCConfig k_full_mesh_pass_through = IntermeshVCConfig::full_mesh_with_pass_through();

// TT_METAL_FABRIC_DISABLE_INTERMESH_VC=1: inter-mesh traffic on VC0, no VC1. Built the same way as
// FabricBuilderContext::compute_intermesh_vc_config.
IntermeshVCConfig make_intermesh_vc_disabled() {
    auto config = IntermeshVCConfig::disabled();
    config.mode = IntermeshVCMode::FULL_MESH;
    config.intermesh_vc_disabled = true;
    return config;
}
const IntermeshVCConfig k_intermesh_vc_disabled = make_intermesh_vc_disabled();

// The set of directions a router's receiver forwards to on one VC.
std::set<RoutingDirection> target_directions(const RouterTurnSet& turn_set, uint32_t vc) {
    std::set<RoutingDirection> out;
    for (const auto& t : turn_set[vc]) {
        EXPECT_TRUE(t.target_direction.has_value());
        out.insert(*t.target_direction);
    }
    return out;
}

void expect_all_targets_on_vc(const RouterTurnSet& turn_set, uint32_t vc, uint32_t expected_target_vc) {
    for (const auto& t : turn_set[vc]) {
        EXPECT_EQ(t.target_vc, expected_target_vc);
    }
}

const std::set<RoutingDirection> k_all_cardinals = {
    RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W};

std::set<RoutingDirection> non_self_cardinals(RoutingDirection facing) {
    auto out = k_all_cardinals;
    out.erase(facing);
    return out;
}

// One chip, named by the only fact that distinguishes the families below: what its Z port is for.
// Every cardinal is an ordinary same-mesh edge. Deriving both facing capability and Z role from
// this set prevents inconsistent pairings; validate_facing_role_consistency is tested directly.
PerDirectionCapabilities chip_with_z(std::optional<EdgeCapability> z_capability) {
    PerDirectionCapabilities caps;
    for (const auto direction : k_all_cardinals) {
        caps.at(direction) = EdgeCapability::INTRAMESH_CARDINAL;
    }
    caps.at(RoutingDirection::Z) = z_capability;
    return caps;
}

}  // namespace

class RouterTurnSetTest : public ::testing::Test {};

// ============================================================================
// 1D: the opposite direction only, regardless of the chip's extra-port role
// ============================================================================

TEST_F(RouterTurnSetTest, Linear1D_WiresOnlyTheOpposite) {
    struct Case {
        Topology topology;
        RoutingDirection facing;
        std::optional<EdgeCapability> z_capability;
    };
    for (const auto& [topology, facing, z_capability] :
         {Case{Topology::Linear, RoutingDirection::N, std::nullopt},
          Case{Topology::Ring, RoutingDirection::E, EdgeCapability::INTRAMESH_EXPRESS}}) {
        const auto turn_set =
            turn_set_for_router(topology, facing, chip_with_z(z_capability), ExpressAxis::NONE, nullptr);
        ASSERT_EQ(turn_set[0].size(), 1);
        EXPECT_EQ(*turn_set[0][0].target_direction, get_opposite_direction(facing));
        EXPECT_EQ(turn_set[0][0].target_vc, 0);
        EXPECT_TRUE(turn_set[1].empty());
    }
}

// ============================================================================
// Non-express 2D
// ============================================================================

TEST_F(RouterTurnSetTest, NonExpress2D_WiresEveryNonSelfCardinal) {
    for (auto facing : k_all_cardinals) {
        const auto turn_set =
            turn_set_for_router(Topology::Mesh, facing, chip_with_z(std::nullopt), ExpressAxis::NONE, nullptr);

        EXPECT_EQ(target_directions(turn_set, 0), non_self_cardinals(facing))
            << "facing " << enchantum::to_string(facing);
        expect_all_targets_on_vc(turn_set, 0, 0);
        EXPECT_TRUE(turn_set[1].empty());
        EXPECT_TRUE(turn_set[2].empty());
    }
}

TEST_F(RouterTurnSetTest, NonExpress2D_BoundaryChipAddsBoundaryTargetOnVC0) {
    // The chip's extra port enters the turn set when it is an intermesh boundary: the three
    // non-self cardinals plus the boundary turn, which stays on VC0.
    for (auto facing : k_all_cardinals) {
        const auto turn_set = turn_set_for_router(
            Topology::Mesh, facing, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, nullptr);

        auto expected = non_self_cardinals(facing);
        expected.insert(RoutingDirection::Z);
        EXPECT_EQ(target_directions(turn_set, 0), expected) << "facing " << enchantum::to_string(facing);
        expect_all_targets_on_vc(turn_set, 0, 0);
    }
}

TEST_F(RouterTurnSetTest, NonExpress2D_VC1MirrorsCardinalsOnly) {
    // VC1 forwards the same cardinal set, but the boundary target stays off VC1: feeding the
    // boundary's VC1 sender while it does not service VC1 would create an undrained channel.
    const auto turn_set = turn_set_for_router(
        Topology::Mesh, RoutingDirection::N, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &k_full_mesh);

    EXPECT_EQ(target_directions(turn_set, 1), non_self_cardinals(RoutingDirection::N));
    expect_all_targets_on_vc(turn_set, 1, 1);

    auto expected_vc0 = non_self_cardinals(RoutingDirection::N);
    expected_vc0.insert(RoutingDirection::Z);
    EXPECT_EQ(target_directions(turn_set, 0), expected_vc0);
}

TEST_F(RouterTurnSetTest, PassThrough_AddsBoundaryTargetOnVC1) {
    // EXPERIMENTAL pass-through (A->B->C) forwards VC1 traffic to the local boundary as well.
    const auto turn_set = turn_set_for_router(
        Topology::Mesh,
        RoutingDirection::E,
        chip_with_z(EdgeCapability::INTERMESH),
        ExpressAxis::NONE,
        &k_full_mesh_pass_through);

    auto expected_vc1 = non_self_cardinals(RoutingDirection::E);
    expected_vc1.insert(RoutingDirection::Z);
    EXPECT_EQ(target_directions(turn_set, 1), expected_vc1);
    expect_all_targets_on_vc(turn_set, 1, 1);
    EXPECT_EQ(turn_set[1].size(), expected_vc1.size());
}

TEST_F(RouterTurnSetTest, PassThrough_NoEffectWithoutBoundaryPort) {
    // Pass-through requested on a chip whose extra port is absent or is a chord: there is no
    // boundary to forward to, so no Z target appears on either VC.
    const auto turn_set = turn_set_for_router(
        Topology::Mesh, RoutingDirection::E, chip_with_z(std::nullopt), ExpressAxis::NONE, &k_full_mesh_pass_through);

    EXPECT_EQ(target_directions(turn_set, 0), non_self_cardinals(RoutingDirection::E));
    EXPECT_EQ(target_directions(turn_set, 1), non_self_cardinals(RoutingDirection::E));
}

// ============================================================================
// The boundary template (Z-facing router whose edge crosses a mesh boundary)
// ============================================================================

TEST_F(RouterTurnSetTest, BoundaryTemplate_FansOutToEveryMeshDirectionOnVC1) {
    // The boundary's whole shape is its from-boundary VC1 fanout: nothing forwards off its VC0
    // receiver (traffic arriving there crosses over onto these same VC1 downstream senders).
    const auto turn_set = turn_set_for_router(
        Topology::Mesh, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &k_full_mesh);

    EXPECT_TRUE(turn_set[0].empty());

    const auto& targets = turn_set[1];
    ASSERT_EQ(targets.size(), 4);
    // Fanout is emitted in cardinal enum order.
    const std::vector<RoutingDirection> expected_order = {
        RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W};
    for (size_t i = 0; i < expected_order.size(); ++i) {
        ASSERT_TRUE(targets[i].target_direction.has_value());
        EXPECT_EQ(*targets[i].target_direction, expected_order[i]);
        EXPECT_EQ(targets[i].target_vc, 1);
    }
}

TEST_F(RouterTurnSetTest, BoundaryTemplate_Requires2DAndVC1) {
    // Its entire shape is the from-boundary fanout, so without VC1 (and without inter-mesh traffic
    // on VC0) or on 1D the boundary router cannot be constructed.
    EXPECT_ANY_THROW(turn_set_for_router(
        Topology::Mesh, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, nullptr));

    EXPECT_ANY_THROW(turn_set_for_router(
        Topology::Linear,
        RoutingDirection::Z,
        chip_with_z(EdgeCapability::INTERMESH),
        ExpressAxis::NONE,
        &k_full_mesh));
}

// ============================================================================
// Intermesh VC disabled: inter-mesh traffic on VC0, the D2D relay carries it on from the landing chip
// ============================================================================

TEST_F(RouterTurnSetTest, IntermeshVCDisabled_BoundaryForwardsOnlyNorthSouthOnVC0) {
    // A landed packet may only go N or S: an E or W turn could close a buffer cycle across meshes.
    const auto turn_set = turn_set_for_router(
        Topology::Mesh,
        RoutingDirection::Z,
        chip_with_z(EdgeCapability::INTERMESH),
        ExpressAxis::NONE,
        &k_intermesh_vc_disabled);

    EXPECT_EQ(target_directions(turn_set, 0), (std::set<RoutingDirection>{RoutingDirection::N, RoutingDirection::S}));
    expect_all_targets_on_vc(turn_set, 0, 0);
    EXPECT_TRUE(turn_set[1].empty());
    EXPECT_TRUE(turn_set[2].empty());
}

TEST_F(RouterTurnSetTest, IntermeshVCDisabled_NoRouterHasVC1Channels) {
    for (const auto facing :
         {RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W, RoutingDirection::Z}) {
        const auto shape = router_vc_shape(
            Topology::Mesh,
            facing,
            chip_with_z(EdgeCapability::INTERMESH),
            ExpressAxis::NONE,
            &k_intermesh_vc_disabled);

        EXPECT_EQ(shape.num_vcs, 1) << "facing " << enchantum::to_string(facing);
        EXPECT_EQ(shape.sender_counts[1], 0) << "facing " << enchantum::to_string(facing);
        EXPECT_EQ(shape.receiver_counts[1], 0) << "facing " << enchantum::to_string(facing);
    }
}

TEST_F(RouterTurnSetTest, IntermeshVCDisabled_OnlyNorthSouthGetTheZSenderSlot) {
    // The Z router feeds N and S on VC0, so only they need one VC0 sender more than a router on a
    // chip without a boundary. E and W keep the plain non-express width.
    for (const auto facing : k_all_cardinals) {
        const auto boundary_chip = router_vc_shape(
            Topology::Mesh,
            facing,
            chip_with_z(EdgeCapability::INTERMESH),
            ExpressAxis::NONE,
            &k_intermesh_vc_disabled);
        const auto plain_chip =
            router_vc_shape(Topology::Mesh, facing, chip_with_z(std::nullopt), ExpressAxis::NONE, nullptr);

        const bool feeds_from_z = facing == RoutingDirection::N || facing == RoutingDirection::S;
        EXPECT_EQ(boundary_chip.sender_counts[0], plain_chip.sender_counts[0] + (feeds_from_z ? 1 : 0))
            << "facing " << enchantum::to_string(facing);
    }
}

TEST_F(RouterTurnSetTest, IntermeshVCDisabled_ExpressBoundaryChipKeepsTheExpressWidth) {
    const auto caps = chip_with_z(EdgeCapability::INTERMESH);
    for (const auto axis : {ExpressAxis::X, ExpressAxis::Y}) {
        SCOPED_TRACE(enchantum::to_string(axis));
        const auto turns =
            turn_set_for_router(Topology::Torus, RoutingDirection::Z, caps, axis, &k_intermesh_vc_disabled);
        EXPECT_EQ(target_directions(turns, 0), (std::set<RoutingDirection>{RoutingDirection::N, RoutingDirection::S}));
        EXPECT_TRUE(turns[1].empty());
        for (const auto facing : k_all_cardinals) {
            SCOPED_TRACE(enchantum::to_string(facing));
            const auto shape = router_vc_shape(Topology::Torus, facing, caps, axis, &k_intermesh_vc_disabled);
            const auto z_slot = builder::get_downstream_sender_channel_for_vc(
                true, 0, eth_chan_directions::Z, builder::routing_direction_to_eth_direction(facing));
            EXPECT_EQ(shape.sender_counts[0], express_vc0_sender_count());
            EXPECT_GT(shape.sender_counts[0], z_slot);
        }
    }
}

// ============================================================================
// The express chord (Z-facing router whose edge is a same-mesh express chord)
// ============================================================================

TEST_F(RouterTurnSetTest, ExpressChord_IsWiredAsAnOrdinaryRoutingDirection) {
    // A chord along Y is a Y resource like N/S: it fans out to all four cardinals as ordinary
    // same-VC turns, on VC0 and VC1 alike (a landed carrier can still decode a Z action).
    const auto turn_set = turn_set_for_router(
        Topology::Torus,
        RoutingDirection::Z,
        chip_with_z(EdgeCapability::INTRAMESH_EXPRESS),
        ExpressAxis::Y,
        &k_full_mesh);

    for (uint32_t vc : {0u, 1u}) {
        // No Z in the set: a router never wires back over its own link.
        EXPECT_EQ(target_directions(turn_set, vc), k_all_cardinals) << "VC" << vc;
        expect_all_targets_on_vc(turn_set, vc, vc);
    }
}

TEST_F(RouterTurnSetTest, ExpressChordOnX_IsWiredAsAnXResource) {
    // A chord along X is mid-X-phase like E/W: dimension order lets it continue only on X, so it
    // feeds E and W and never turns back into N/S.
    const auto turn_set = turn_set_for_router(
        Topology::Torus,
        RoutingDirection::Z,
        chip_with_z(EdgeCapability::INTRAMESH_EXPRESS),
        ExpressAxis::X,
        &k_full_mesh);

    const std::set<RoutingDirection> x_cardinals = {RoutingDirection::E, RoutingDirection::W};
    for (uint32_t vc : {0u, 1u}) {
        EXPECT_EQ(target_directions(turn_set, vc), x_cardinals) << "VC" << vc;
        expect_all_targets_on_vc(turn_set, vc, vc);
    }
}

TEST_F(RouterTurnSetTest, ExpressOnX_CardinalTurnSets) {
    // E/W may continue onto the chord but not into Y; N/S keep every turn, Z included.
    const auto chip = chip_with_z(EdgeCapability::INTRAMESH_EXPRESS);
    for (const auto facing : k_all_cardinals) {
        const auto turn_set = turn_set_for_router(Topology::Torus, facing, chip, ExpressAxis::X, &k_full_mesh);
        std::set<RoutingDirection> expected;
        if (facing == RoutingDirection::E || facing == RoutingDirection::W) {
            expected = {get_opposite_direction(facing), RoutingDirection::Z};
        } else {
            expected = non_self_cardinals(facing);
            expected.insert(RoutingDirection::Z);
        }
        for (uint32_t vc : {0u, 1u}) {
            EXPECT_EQ(target_directions(turn_set, vc), expected)
                << "facing " << enchantum::to_string(facing) << ", VC" << vc;
        }
    }
}

TEST_F(RouterTurnSetTest, ExpressChord_RequiresExpressEnabledAnd2D) {
    EXPECT_ANY_THROW(turn_set_for_router(
        Topology::Torus,
        RoutingDirection::Z,
        chip_with_z(EdgeCapability::INTRAMESH_EXPRESS),
        ExpressAxis::NONE,
        nullptr));

    EXPECT_ANY_THROW(turn_set_for_router(
        Topology::Linear,
        RoutingDirection::Z,
        chip_with_z(EdgeCapability::INTRAMESH_EXPRESS),
        ExpressAxis::Y,
        nullptr));
}

TEST_F(RouterTurnSetTest, CardinalCapabilityOnZFacingIsAConfigurationError) {
    // Direction letter and capability disagree: a same-mesh Z edge is an express chord and must
    // carry INTRAMESH_EXPRESS; an ordinary cardinal-capability Z edge cannot exist.
    EXPECT_ANY_THROW(turn_set_for_router(
        Topology::Mesh,
        RoutingDirection::Z,
        chip_with_z(EdgeCapability::INTRAMESH_CARDINAL),
        ExpressAxis::NONE,
        &k_full_mesh));
    EXPECT_ANY_THROW(router_vc_shape(
        Topology::Mesh,
        RoutingDirection::Z,
        chip_with_z(EdgeCapability::INTRAMESH_CARDINAL),
        ExpressAxis::NONE,
        nullptr));
}

// ============================================================================
// Role/capability cross-check: the two spellings of the chip's extra port must agree
// ============================================================================

TEST_F(RouterTurnSetTest, ExtraPortRoleAndCapabilityCannotDisagree) {
    // A Z-facing intermesh edge means the chip's extra port IS the boundary, and a same-mesh Z
    // edge means it is the chord. Claiming otherwise describes an impossible chip.
    //
    // The derivations no longer take the role beside the capability -- they read it off the
    // capability set -- so these pairings can no longer be handed to them at all, which is a
    // stronger guarantee than rejecting them at runtime. What is left to test is the cross-check
    // itself, which still guards every caller carrying the two facts separately, and that the
    // set-derived spelling produces the agreeing half of each pair.
    EXPECT_ANY_THROW(validate_facing_role_consistency(RoutingDirection::Z, EdgeCapability::INTERMESH, ZPortRole::NONE));
    EXPECT_ANY_THROW(
        validate_facing_role_consistency(RoutingDirection::Z, EdgeCapability::INTERMESH, ZPortRole::EXPRESS_CHORD));
    EXPECT_ANY_THROW(
        validate_facing_role_consistency(RoutingDirection::Z, EdgeCapability::INTRAMESH_EXPRESS, ZPortRole::NONE));
    EXPECT_ANY_THROW(validate_facing_role_consistency(
        RoutingDirection::Z, EdgeCapability::INTRAMESH_EXPRESS, ZPortRole::INTERMESH_BOUNDARY));

    EXPECT_EQ(z_role_of(chip_with_z(EdgeCapability::INTERMESH)), ZPortRole::INTERMESH_BOUNDARY);
    EXPECT_EQ(z_role_of(chip_with_z(EdgeCapability::INTRAMESH_EXPRESS)), ZPortRole::EXPRESS_CHORD);
    EXPECT_EQ(z_role_of(chip_with_z(std::nullopt)), ZPortRole::NONE);
}

TEST_F(RouterTurnSetTest, CardinalFacingRejectsExpressCapability) {
    // An express chord lives on the chip's extra port; a cardinal-facing router cannot carry it,
    // no matter what the chip's Z port is doing.
    auto caps = chip_with_z(EdgeCapability::INTRAMESH_EXPRESS);
    caps.at(RoutingDirection::N) = EdgeCapability::INTRAMESH_EXPRESS;

    EXPECT_ANY_THROW(turn_set_for_router(Topology::Torus, RoutingDirection::N, caps, ExpressAxis::Y, nullptr));
    EXPECT_ANY_THROW(router_vc_shape(Topology::Torus, RoutingDirection::N, caps, ExpressAxis::Y, nullptr));
}

// Express routing with an intermesh seam on a cardinal port.

namespace {

// One chip of the destination mesh: cardinals are ordinary same-mesh edges except for an optional
// seam direction, and the extra port is the express chord.
PerDirectionCapabilities express_chip_with_seam(std::optional<RoutingDirection> seam_facing) {
    auto caps = chip_with_z(EdgeCapability::INTRAMESH_EXPRESS);
    if (seam_facing.has_value()) {
        caps.at(*seam_facing) = EdgeCapability::INTERMESH;
    }
    return caps;
}

RouterVcShape express_shape_of(
    RoutingDirection facing, std::optional<RoutingDirection> seam_facing, ExpressAxis express_axis = ExpressAxis::Y) {
    return router_vc_shape(Topology::Torus, facing, express_chip_with_seam(seam_facing), express_axis, &k_full_mesh);
}

RouterTurnSet express_turns_of(
    RoutingDirection facing, std::optional<RoutingDirection> seam_facing, ExpressAxis express_axis = ExpressAxis::Y) {
    return turn_set_for_router(
        Topology::Torus, facing, express_chip_with_seam(seam_facing), express_axis, &k_full_mesh);
}

}  // namespace

TEST_F(RouterTurnSetTest, ExpressCardinalSeam_IsNotTheBoundaryTemplate) {
    // Only a Z-facing intermesh router uses the boundary template.
    const auto seam = express_turns_of(RoutingDirection::S, RoutingDirection::S);
    EXPECT_FALSE(seam[0].empty()) << "a cardinal seam still forwards on VC0";
    EXPECT_EQ(target_directions(seam, 1), target_directions(express_turns_of(RoutingDirection::S, std::nullopt), 1));
}

TEST_F(RouterTurnSetTest, ExpressCardinalSeam_XRouterKeepsTheSeamAsATarget) {
    // An intermesh egress is exempt from the intramesh X-to-Y restriction.
    for (const auto seam_facing : {RoutingDirection::N, RoutingDirection::S}) {
        for (const auto x_facing : {RoutingDirection::E, RoutingDirection::W}) {
            SCOPED_TRACE(
                "seam " + std::string(enchantum::to_string(seam_facing)) + ", facing " +
                std::string(enchantum::to_string(x_facing)));

            const auto turns = express_turns_of(x_facing, seam_facing);
            const auto expected = std::set<RoutingDirection>{get_opposite_direction(x_facing), seam_facing};

            EXPECT_EQ(target_directions(turns, 0), expected);
            EXPECT_EQ(target_directions(turns, 1), expected);

            // The ordinary Y cardinal on the same chip is still unwired, so the exemption is the
            // seam's capability rather than a hole in dimension order.
            EXPECT_EQ(
                target_directions(express_turns_of(x_facing, std::nullopt), 0),
                std::set<RoutingDirection>{get_opposite_direction(x_facing)});
        }
    }
}

TEST_F(RouterTurnSetTest, ExpressCardinalSeam_EveryWiredVc1TurnIsPlaceableDownstream) {
    // Every wired VC1 turn must map to a sender slot owned by the downstream shape, on either axis.
    for (const auto express_axis : {ExpressAxis::Y, ExpressAxis::X}) {
        for (const auto seam_facing : {std::optional<RoutingDirection>{}, std::optional{RoutingDirection::S}}) {
            for (const auto producer :
                 {RoutingDirection::N,
                  RoutingDirection::E,
                  RoutingDirection::S,
                  RoutingDirection::W,
                  RoutingDirection::Z}) {
                SCOPED_TRACE(
                    "axis " + std::string(enchantum::to_string(express_axis)) + ", seam " +
                    std::string(seam_facing ? enchantum::to_string(*seam_facing) : "none") + ", producer " +
                    std::string(enchantum::to_string(producer)));

                const auto turns = express_turns_of(producer, seam_facing, express_axis);
                for (const auto& target : turns[1]) {
                    ASSERT_TRUE(target.target_direction.has_value());
                    const auto egress = *target.target_direction;
                    const auto egress_shape = express_shape_of(egress, seam_facing, express_axis);

                    const uint32_t slot = builder::get_downstream_sender_channel_for_vc(
                        true,
                        target.target_vc,
                        builder::routing_direction_to_eth_direction(producer),
                        builder::routing_direction_to_eth_direction(egress));

                    EXPECT_LT(slot, egress_shape.sender_counts[target.target_vc])
                        << "VC" << target.target_vc << " turn " << enchantum::to_string(producer) << " -> "
                        << enchantum::to_string(egress) << " is wired but lands on slot " << slot
                        << ", outside the downstream's " << egress_shape.sender_counts[target.target_vc]
                        << " sender channel(s)";

                    const builder::RouterProducerSlots slots(
                        builder::routing_direction_to_eth_direction(egress), egress_shape.sender_counts);
                    const auto by_slots =
                        slots.channel_for(target.target_vc, builder::routing_direction_to_eth_direction(producer));
                    ASSERT_TRUE(by_slots.has_value()) << "RouterProducerSlots has no channel for a wired producer";
                    EXPECT_EQ(*by_slots, slot) << "producer-slot mapping disagrees with the bijection";
                }
            }
        }
    }
}

// A line of meshes, one chip each. `both_ways` stores the reverse edge too; the hop check treats either as a link.
InterMeshConnectivity mesh_line(uint32_t mesh_count, bool both_ways) {
    InterMeshConnectivity connectivity(mesh_count);
    for (uint32_t mesh = 0; mesh < mesh_count; ++mesh) {
        connectivity[mesh].resize(1);
    }
    for (uint32_t mesh = 0; mesh + 1 < mesh_count; ++mesh) {
        connectivity[mesh][0].emplace(MeshId{mesh + 1}, RouterEdge{RoutingDirection::Z, {0}, 1});
        if (both_ways) {
            connectivity[mesh + 1][0].emplace(MeshId{mesh}, RouterEdge{RoutingDirection::Z, {0}, 1});
        }
    }
    return connectivity;
}

uint32_t sender_channel_total(const RouterVcShape& shape) {
    uint32_t total = 0;
    for (uint32_t count : shape.sender_counts) {
        total += count;
    }
    return total;
}

IntermeshVCConfig inter_domain_with(bool pass_through) {
    auto config = pass_through ? IntermeshVCConfig::full_mesh_with_pass_through() : IntermeshVCConfig::full_mesh();
    config.requires_vc2 = true;
    config.vc2_forwards = true;
    return config;
}

TEST_F(RouterTurnSetTest, IntermeshHop_ExceedsOneOnlyPastADirectNeighbor) {
    EXPECT_FALSE(intermesh_graph_exceeds_one_hop(mesh_line(1, true)));
    EXPECT_FALSE(intermesh_graph_exceeds_one_hop(mesh_line(2, true)));
    EXPECT_FALSE(intermesh_graph_exceeds_one_hop(mesh_line(2, false)));
    EXPECT_TRUE(intermesh_graph_exceeds_one_hop(mesh_line(3, true)));
    EXPECT_TRUE(intermesh_graph_exceeds_one_hop(mesh_line(3, false)));
    EXPECT_TRUE(intermesh_graph_exceeds_one_hop(mesh_line(4, true)));

    // A triangle: every pair is one hop, so no mesh has to forward for another.
    InterMeshConnectivity triangle(3);
    for (uint32_t mesh = 0; mesh < 3; ++mesh) {
        triangle[mesh].resize(1);
    }
    for (uint32_t mesh = 0; mesh < 3; ++mesh) {
        triangle[mesh][0].emplace(MeshId{(mesh + 1) % 3}, RouterEdge{RoutingDirection::Z, {0}, 1});
    }
    EXPECT_FALSE(intermesh_graph_exceeds_one_hop(triangle));
}

TEST_F(RouterTurnSetTest, InterDomainPassThrough_BoundaryVC1TargetsZAndZRouterServicesVC1) {
    // Inter-domain plus pass-through: a boundary cardinal's VC1 turns to Z, and the Z router services
    // VC1 so that sender drains. The same shapes stay inside the 13-sender ceiling (5 VC0 + 4 VC1 + 4 VC2).
    const auto pass_through = inter_domain_with(true);
    const auto cardinal = router_archetype(
        Topology::Mesh, RoutingDirection::E, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &pass_through);
    EXPECT_TRUE(target_directions(cardinal.turns, 1).contains(RoutingDirection::Z));
    expect_all_targets_on_vc(cardinal.turns, 1, 1);
    EXPECT_TRUE(pass_through.vc1_serviced_for(/*is_inter_mesh=*/true));
    check_vc_shape(cardinal.shape);
    EXPECT_LE(sender_channel_total(cardinal.shape), builder_config::num_max_sender_channels);

    const auto z_router = router_archetype(
        Topology::Mesh, RoutingDirection::Z, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &pass_through);
    EXPECT_FALSE(z_router.turns[1].empty());
    expect_all_targets_on_vc(z_router.turns, 1, 1);
    check_vc_shape(z_router.shape);
    EXPECT_LE(sender_channel_total(z_router.shape), builder_config::num_max_sender_channels);

    // Two-mesh inter-domain stays on FULL_MESH: VC1 does not leave the mesh, and the Z router does not
    // service VC1.
    const auto full_mesh = inter_domain_with(false);
    const auto full_mesh_cardinal = turn_set_for_router(
        Topology::Mesh, RoutingDirection::E, chip_with_z(EdgeCapability::INTERMESH), ExpressAxis::NONE, &full_mesh);
    EXPECT_FALSE(target_directions(full_mesh_cardinal, 1).contains(RoutingDirection::Z));
    EXPECT_FALSE(full_mesh.vc1_serviced_for(/*is_inter_mesh=*/true));
    EXPECT_TRUE(full_mesh.vc1_serviced_for(/*is_inter_mesh=*/false));
}
