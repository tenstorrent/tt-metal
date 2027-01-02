// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Local invariants of FabricConnectionsSpec: its targets, and that their kind matches the fabric mode.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <stdexcept>

#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "metal2_host_api/test_helpers/fabric_mock_fixture.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal {
namespace {

using test_helpers::MakeFabricConnectionForTest;
using test_helpers::MakeSpecWithFabricConnectionForTest;
using test_helpers::ProgramSpecFabric1DTest;
using test_helpers::ProgramSpecFabric2DTest;
using test_helpers::ProgramSpecTestQuasar;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

TEST_F(ProgramSpecFabric1DTest, CPU_FabricConnectionToNeighbourDirectionIsAccepted) {
    // A 1D connection toward the neighbouring chip is a valid spec.
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{fixture_neighbour_direction()}));
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricConnectionWithoutTargetsFails) {
    // A fabric connections spec has at least one target.
    ProgramSpec spec =
        MakeSpecWithFabricConnectionForTest(MakeFabricConnectionForTest(experimental::Fabric1DTargets{}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricConnectionsSpec 'conn' has no targets")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricConnectionWithoutLinksFails) {
    // A fabric connections spec gives at least one node a link.
    experimental::FabricConnectionsSpec connection =
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{fixture_neighbour_direction()});
    connection.links = {};
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(connection);
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricConnectionsSpec 'conn' has no links")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricConnectionWithRepeatedDirectionFails) {
    // A fabric connections spec names each target once.
    const tt_fabric::RoutingDirection direction = fixture_neighbour_direction();
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{direction, direction}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricConnectionsSpec 'conn' has a target more than once")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricConnectionToCentreDirectionFails) {
    // A direction target is N, E, S, W or Z.
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{tt_fabric::RoutingDirection::C}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("a direction target is N, E, S, W or Z")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricConnectionToDirectionWithoutNeighbourFails) {
    // A direction target has a fabric neighbour on each device that the Program runs on; the op handles edges.
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{fixture_direction_without_neighbour()}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(::testing::AllOf(
            HasSubstr("has no fabric neighbour in direction"), HasSubstr("Hint: the op handles the edges"))));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricConnectionWith2DTargetsOn1DFabricFails) {
    // Peer targets need a 2D fabric.
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(
        MakeFabricConnectionForTest(experimental::Fabric2DTargets{fixture_neighbour_fabric_node_id()}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("has 2D targets, but the fabric is not in a 2D")));
}

TEST_F(ProgramSpecFabric2DTest, CPU_FabricConnectionWith1DTargetsOn2DFabricFails) {
    // Direction targets need a 1D fabric.
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{fixture_neighbour_direction()}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("has 1D targets, but the fabric is not in a 1D")));
}

TEST_F(ProgramSpecTestQuasar, CPU_FabricConnectionOnGen2WithoutFlatAddressingFails) {
    // Fabric connections are not supported on 2nd-gen architectures without flat addressing.
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{tt_fabric::RoutingDirection::E}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(*mesh_device_, spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("except on a fabric with flat addressing")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricConnectionWithOtherNumberOfDeviceTargetsFails) {
    // A device in device_targets has as many targets as `targets`.
    auto connection = MakeFabricConnectionForTest(experimental::Fabric1DTargets{fixture_neighbour_direction()});
    connection.device_targets = {
        {distributed::MeshCoordinate(0, 0),
         experimental::Fabric1DTargets{fixture_neighbour_direction(), fixture_other_neighbour_direction()}}};
    const ProgramSpec spec = MakeSpecWithFabricConnectionForTest(std::move(connection));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("differ from `targets` in kind or number")));
}

}  // namespace
}  // namespace tt::tt_metal
