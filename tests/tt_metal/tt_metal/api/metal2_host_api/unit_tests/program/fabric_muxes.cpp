// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fabric muxes (ProgramAdvancedOptions::fabric_muxes): the mux kernels that the runtime runs on the mux node, and the
// per-node mux args that a client kernel receives.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <vector>

#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "metal2_host_api/test_helpers/fabric_mock_fixture.hpp"

namespace tt::tt_metal {
namespace {

using test_helpers::ClientRuntimeArgsForTest;
using test_helpers::KernelsOnNodeForTest;
using test_helpers::LegacyConnectionArgsForTest;
using test_helpers::MakeFabricConnectionForTest;
using test_helpers::MakeFabricMuxForTest;
using test_helpers::MakeSpecWithFabricMuxForTest;
using test_helpers::ProgramSpecFabric1DTest;
using ::testing::ElementsAre;

// The word of a V1 or V2 client's mux args that holds the client's channel.
constexpr size_t kFabricMuxChannelWordForTest = 2;

// Not a public API: the words of a V1 client's mux args that hold the termination master's NOC coordinates, and the
// word that is 1 only for the termination master (fabric_mux_v1_binding::Word).
constexpr size_t kV1TerminationMasterNocXWordForTest = 16;
constexpr size_t kV1TerminationMasterNocYWordForTest = 17;
constexpr size_t kV1IsTerminationMasterWordForTest = 20;

// Not a public API: the channel word of each node of kernel "client" in MakeSpecWithFabricMuxForTest.
std::set<uint32_t> ClientChannelsForTest(distributed::MeshWorkload& workload) {
    std::set<uint32_t> channels;
    for (const CoreCoord& node : test_helpers::kFabricMuxClientNodesForTest) {
        channels.insert(ClientRuntimeArgsForTest(workload, node).at(kFabricMuxChannelWordForTest));
    }
    return channels;
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxRunsOneKernelOnItsNode) {
    // The runtime runs one kernel of a V1 mux on the mux node.
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction())));
    EXPECT_EQ(KernelsOnNodeForTest(workload, NodeCoord{0, 0}).size(), 1u);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V2MuxRunsTwoKernelsOnItsNode) {
    // The runtime runs the forwarder and the manager of a V2 mux on the mux node.
    distributed::MeshWorkload workload(
        fixture_device(),
        MakeSpecWithFabricMuxForTest(
            MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{})));
    EXPECT_EQ(KernelsOnNodeForTest(workload, NodeCoord{0, 0}).size(), 2u);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxRouterArgsMatchLegacyConnectionArgs) {
    // A V1 mux kernel's runtime args end with the args that append_fabric_connection_rt_args gives its connection.
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction())));
    const std::vector<uint32_t> mux_args =
        KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->runtime_args(NodeCoord{0, 0});
    const std::vector<uint32_t> legacy =
        LegacyConnectionArgsForTest(fixture_device(), fixture_neighbour_fabric_node_id());
    ASSERT_GE(mux_args.size(), legacy.size());
    EXPECT_EQ(std::vector<uint32_t>(mux_args.end() - legacy.size(), mux_args.end()), legacy);
}

TEST_F(ProgramSpecFabric1DTest, CPU_ClientsOfV1MuxGetOneChannelEach) {
    // Each node of a V1 mux's client kernel gets a channel of its own.
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction())));
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    EXPECT_THAT(ClientChannelsForTest(workload), ElementsAre(0u, 1u, 2u));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1ClientArgsNameTheTerminationMasterNode) {
    // Each V1 client's mux args name the node of the termination master that the spec gives.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(
        fixture_neighbour_direction(),
        experimental::FabricMuxSpecV1Config{
            .termination_master = {.kernel = KernelSpecName{"client"}, .node = NodeCoord{3, 0}}});
    distributed::MeshWorkload workload(fixture_device(), MakeSpecWithFabricMuxForTest(mux));
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    const CoreCoord master_virtual = fixture_device().worker_core_from_logical_core(NodeCoord{3, 0});
    const std::vector<uint32_t> args = ClientRuntimeArgsForTest(workload, NodeCoord{1, 0});
    ASSERT_GT(args.size(), kV1TerminationMasterNocYWordForTest);
    EXPECT_THAT(
        std::vector<uint32_t>(
            args.begin() + kV1TerminationMasterNocXWordForTest, args.begin() + kV1TerminationMasterNocYWordForTest + 1),
        ElementsAre(master_virtual.x, master_virtual.y));
}

TEST_F(ProgramSpecFabric1DTest, CPU_OnlyTheV1TerminationMasterIsMarkedAsMaster) {
    // Only the termination master's mux args mark it as the termination master.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(
        fixture_neighbour_direction(),
        experimental::FabricMuxSpecV1Config{
            .termination_master = {.kernel = KernelSpecName{"client"}, .node = NodeCoord{3, 0}}});
    distributed::MeshWorkload workload(fixture_device(), MakeSpecWithFabricMuxForTest(mux));
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    std::vector<uint32_t> master_words;
    for (const CoreCoord& node : test_helpers::kFabricMuxClientNodesForTest) {
        master_words.push_back(ClientRuntimeArgsForTest(workload, node).at(kV1IsTerminationMasterWordForTest));
    }
    EXPECT_THAT(master_words, ElementsAre(0u, 0u, 1u));
}

TEST_F(ProgramSpecFabric1DTest, CPU_ClientsOfV2MuxGetOneChannelEach) {
    // Each node of a V2 mux's client kernel gets a channel of its own.
    distributed::MeshWorkload workload(
        fixture_device(),
        MakeSpecWithFabricMuxForTest(
            MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{})));
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    EXPECT_THAT(ClientChannelsForTest(workload), ElementsAre(0u, 1u, 2u));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V2ClientArgsNameTheMuxNode) {
    // A V2 client's mux args start with the virtual coordinates of the mux node.
    distributed::MeshWorkload workload(
        fixture_device(),
        MakeSpecWithFabricMuxForTest(
            MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{})));
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    const CoreCoord mux_virtual = fixture_device().worker_core_from_logical_core(NodeCoord{0, 0});
    const std::vector<uint32_t> args = ClientRuntimeArgsForTest(workload, NodeCoord{1, 0});
    ASSERT_GE(args.size(), 2u);
    EXPECT_THAT(std::vector<uint32_t>(args.begin(), args.begin() + 2), ElementsAre(mux_virtual.x, mux_virtual.y));
}

TEST_F(ProgramSpecFabric1DTest, CPU_MuxClientArgsFollowFabricConnectionArgs) {
    // A kernel that binds a fabric connection and a mux gets its connection args first, then its 12 V2 mux args.
    experimental::FabricConnectionsSpec connection =
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{fixture_neighbour_direction()});
    connection.links = {{NodeCoord{1, 0}, 1}};
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{}), NodeCoord{1, 0});
    spec.kernels[0].advanced_options.fabric_connection_bindings = {experimental::FabricConnectionBinding{
        .fabric_connections_spec_name = connection.unique_id, .accessor_name = "conn"}};
    spec.advanced_options.fabric_connections = {connection};
    distributed::MeshWorkload workload(fixture_device(), spec);
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    std::vector<uint32_t> args = ClientRuntimeArgsForTest(workload, NodeCoord{1, 0});
    const std::vector<uint32_t> legacy = LegacyConnectionArgsForTest(
        fixture_device(), fixture_neighbour_fabric_node_id(), distributed::MeshCoordinate(0, 0), /*link=*/1);
    ASSERT_GE(args.size(), legacy.size());
    EXPECT_EQ(std::vector<uint32_t>(args.begin(), args.begin() + legacy.size()), legacy);
    EXPECT_EQ(args.size(), legacy.size() + 12);
}

}  // namespace
}  // namespace tt::tt_metal
