// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fabric 2D connections (ProgramAdvancedOptions::fabric_connections with peer targets): the per-node connection args
// that a bound kernel receives. On every node of the kernel, each target of a binding owns these runtime-arg words:
// [the connection args that append_fabric_connection_rt_args gives, peer chip id, peer mesh id].

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "metal2_host_api/test_helpers/fabric_mock_fixture.hpp"

namespace tt::tt_metal {
namespace {

using test_helpers::LegacyConnectionArgsForTest;
using test_helpers::MakeFabricConnectionForTest;
using test_helpers::MakeSpecWithFabricConnectionForTest;
using test_helpers::ProgramSpecFabric2DMeshTest;
using test_helpers::ProgramSpecFabric2DTest;
using test_helpers::WriterRuntimeArgsForTest;
using test_helpers::WriterRuntimeArgsOnDeviceForTest;
using ::testing::_;
using ::testing::ElementsAre;

// Not a public API: the number of chips in mesh `mesh_id` of the fabric of `mesh_device`.
tt_fabric::LogicalChipId ChipsInMeshForTest(distributed::MeshDevice& mesh_device, tt_fabric::MeshId mesh_id) {
    const auto& control_plane = mesh_device.impl().metal_context().get_control_plane();
    return static_cast<tt_fabric::LogicalChipId>(control_plane.get_physical_mesh_shape(mesh_id).mesh_size());
}

TEST_F(ProgramSpecFabric2DTest, CPU_ConnectionToPeerMatchesLegacyConnectionArgs) {
    // A peer target gets the args of append_fabric_connection_rt_args, then the peer's ids.
    const tt_fabric::FabricNodeId peer = fixture_neighbour_fabric_node_id();
    ProgramSpec spec =
        MakeSpecWithFabricConnectionForTest(MakeFabricConnectionForTest(experimental::Fabric2DTargets{peer}));
    distributed::MeshWorkload workload(fixture_device(), spec);
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    std::vector<uint32_t> expected = LegacyConnectionArgsForTest(fixture_device(), peer);
    expected.insert(expected.end(), {peer.chip_id, *peer.mesh_id});
    EXPECT_EQ(WriterRuntimeArgsForTest(workload, NodeCoord{0, 0}), expected);
}

TEST_F(ProgramSpecFabric2DTest, CPU_ConnectionToOwnDeviceFails) {
    // A peer target is another fabric node.
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(
        MakeFabricConnectionForTest(experimental::Fabric2DTargets{fixture_fabric_node_id()}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("is the Program's own fabric node")));
}

TEST_F(ProgramSpecFabric2DTest, CPU_ConnectionToPeerOutsideTheSystemFails) {
    // A peer target is a fabric node of the system.
    const tt_fabric::FabricNodeId outside_peer(fixture_fabric_node_id().mesh_id, 1000);
    ProgramSpec spec =
        MakeSpecWithFabricConnectionForTest(MakeFabricConnectionForTest(experimental::Fabric2DTargets{outside_peer}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("is not a fabric node of the system")));
}

TEST_F(ProgramSpecFabric2DTest, CPU_ConnectionToPeerOneChipPastTheEndOfTheMeshFails) {
    // A peer target's chip id is less than the number of chips in its mesh.
    const tt_fabric::FabricNodeId own = fixture_fabric_node_id();
    const tt_fabric::FabricNodeId past_the_end(own.mesh_id, ChipsInMeshForTest(fixture_device(), own.mesh_id));
    ProgramSpec spec =
        MakeSpecWithFabricConnectionForTest(MakeFabricConnectionForTest(experimental::Fabric2DTargets{past_the_end}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("is not a fabric node of the system")));
}

TEST_F(ProgramSpecFabric2DMeshTest, CPU_RangedProgramToPeerConnectsEachDeviceTowardItsOwnFirstHop) {
    // On a Program on two devices, each device connects a peer target through the router of its own first hop.
    const distributed::MeshCoordinate first(0, 0);
    const distributed::MeshCoordinate second(0, 1);
    const tt_fabric::FabricNodeId peer = fixture_fabric_node_id(distributed::MeshCoordinate(1, 1));
    ProgramSpec spec =
        MakeSpecWithFabricConnectionForTest(MakeFabricConnectionForTest(experimental::Fabric2DTargets{peer}));
    distributed::MeshWorkload workload(
        fixture_mesh_device(), {{distributed::MeshCoordinateRange(first, second), spec}});
    const uint32_t first_router = LegacyConnectionArgsForTest(fixture_mesh_device(), peer, first)[0];
    const uint32_t second_router = LegacyConnectionArgsForTest(fixture_mesh_device(), peer, second)[0];
    EXPECT_THAT(
        WriterRuntimeArgsOnDeviceForTest(workload, first, NodeCoord{0, 0}), ElementsAre(first_router, _, _, _, _));
    EXPECT_THAT(
        WriterRuntimeArgsOnDeviceForTest(workload, second, NodeCoord{0, 0}), ElementsAre(second_router, _, _, _, _));
}

TEST_F(ProgramSpecFabric2DMeshTest, CPU_RangedProgramWithPeerThatIsOneOfItsDevicesFails) {
    // On each device of a Program on several devices, a peer target is another fabric node.
    ProgramSpec spec = MakeSpecWithFabricConnectionForTest(MakeFabricConnectionForTest(
        experimental::Fabric2DTargets{fixture_fabric_node_id(distributed::MeshCoordinate(0, 1))}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_mesh_device(), spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("is the Program's own fabric node")));
}

TEST_F(ProgramSpecFabric2DMeshTest, CPU_DeviceTargetsConnectEachDeviceToItsOwnPeer) {
    // On a Program on two devices, a device in device_targets connects to its own peers, and the other to `targets`.
    const distributed::MeshCoordinate first(0, 0);
    const distributed::MeshCoordinate second(0, 1);
    const tt_fabric::FabricNodeId first_peer = fixture_fabric_node_id(second);
    const tt_fabric::FabricNodeId second_peer = fixture_fabric_node_id(first);
    auto connection = MakeFabricConnectionForTest(experimental::Fabric2DTargets{first_peer});
    connection.device_targets = {{second, experimental::Fabric2DTargets{second_peer}}};
    const ProgramSpec spec = MakeSpecWithFabricConnectionForTest(std::move(connection));
    distributed::MeshWorkload workload(
        fixture_mesh_device(), {{distributed::MeshCoordinateRange(first, second), spec}});
    const uint32_t first_router = LegacyConnectionArgsForTest(fixture_mesh_device(), first_peer, first)[0];
    const uint32_t second_router = LegacyConnectionArgsForTest(fixture_mesh_device(), second_peer, second)[0];
    EXPECT_THAT(
        WriterRuntimeArgsOnDeviceForTest(workload, first, NodeCoord{0, 0}),
        ElementsAre(first_router, _, _, first_peer.chip_id, *first_peer.mesh_id));
    EXPECT_THAT(
        WriterRuntimeArgsOnDeviceForTest(workload, second, NodeCoord{0, 0}),
        ElementsAre(second_router, _, _, second_peer.chip_id, *second_peer.mesh_id));
}

}  // namespace
}  // namespace tt::tt_metal
