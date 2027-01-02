// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fabric muxes (ProgramAdvancedOptions::fabric_muxes): the mux kernels that the runtime runs on the mux node, and the
// per-node mux args that a client kernel receives.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/fmt.hpp>

#include "fabric/metal2_fabric_mux_config_access.hpp"
#include "metal2_host_api/test_helpers/fabric_mock_fixture.hpp"

namespace tt::tt_metal {
namespace {

using test_helpers::ClientRuntimeArgsForTest;
using test_helpers::KernelRuntimeArgsOnDeviceForTest;
using test_helpers::KernelsOnNodeForTest;
using test_helpers::LegacyConnectionArgsForTest;
using test_helpers::MakeFabricConnectionForTest;
using test_helpers::MakeFabricMuxForTest;
using test_helpers::MakeSpecWithFabricMuxForTest;
using test_helpers::ProgramSpecFabric1DMeshTest;
using test_helpers::ProgramSpecFabric1DTest;
using test_helpers::ProgramSpecFabric2DTest;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::IsSupersetOf;

// Not a public API: the word of a V1 or V2 client's mux args that holds the client's channel.
constexpr size_t kFabricMuxChannelWordForTest = 2;

// Not a public API: the word of a V1 or V2 client's mux args that holds the mux's num_buffers_per_client.
constexpr size_t kFabricMuxNumBuffersPerClientWordForTest = 3;

// Not a public API: the words of a V1 client's mux args that hold the semaphore in which the mux publishes its map's
// address, and the number of clients of the mux (binding_details::fabric_mux_v1::Word).
constexpr size_t kV1L1BaseSemaphoreWordForTest = 5;
constexpr size_t kV1NumClientsWordForTest = 19;

// Not a public API: the word of a V2 client's mux args that holds the semaphore in which the mux publishes its map's
// address (FabricMuxV2Config::append_client_connection_rt_args).
constexpr size_t kV2L1BaseSemaphoreWordForTest = 11;

// Not a public API: the words of a V1 client's mux args that hold the termination master's NOC coordinates, and the
// word that is 1 only for the termination master (binding_details::fabric_mux_v1::Word).
constexpr size_t kV1TerminationMasterNocXWordForTest = 16;
constexpr size_t kV1TerminationMasterNocYWordForTest = 17;
constexpr size_t kV1IsTerminationMasterWordForTest = 20;

// Not a public API: the set of channel words of the nodes of kernel "client" in MakeSpecWithFabricMuxForTest.
std::set<uint32_t> ClientChannelsForTest(distributed::MeshWorkload& workload) {
    std::set<uint32_t> channels;
    for (const CoreCoord& node : test_helpers::kFabricMuxClientNodesForTest) {
        channels.insert(ClientRuntimeArgsForTest(workload, node).at(kFabricMuxChannelWordForTest));
    }
    return channels;
}

// Not a public API: the channel word of each node of kernel `kernel_name`, in the order of
// test_helpers::kFabricMuxClientNodesForTest.
std::vector<uint32_t> KernelChannelsForTest(distributed::MeshWorkload& workload, const std::string& kernel_name) {
    Program& program = workload.get_programs().begin()->second;
    std::vector<uint32_t> channels;
    for (const CoreCoord& node : test_helpers::kFabricMuxClientNodesForTest) {
        channels.push_back(
            program.impl().get_kernel_by_spec_name(kernel_name)->runtime_args(node).at(kFabricMuxChannelWordForTest));
    }
    return channels;
}

// Not a public API: the hash of kernel "client", which keys its compiled binary.
uint64_t ClientKernelHashForTest(distributed::MeshWorkload& workload) {
    return workload.get_programs().begin()->second.impl().get_kernel_by_spec_name("client")->compute_hash();
}

// Not a public API: the handle of the mux kernel on the mux node {0, 0} that runs on `processor`.
KernelHandle MuxKernelHandleForTest(distributed::MeshWorkload& workload, DataMovementProcessor processor) {
    Program& program = workload.get_programs().begin()->second;
    const uint32_t tensix = MetalContext::instance(program.impl().get_context_id())
                                .hal()
                                .get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
    for (const auto& [handle, kernel] : program.impl().get_kernels(tensix)) {
        if (kernel->is_on_logical_core(NodeCoord{0, 0}) &&
            std::get<DataMovementConfig>(kernel->config()).processor == processor) {
            return handle;
        }
    }
    TT_THROW("No mux kernel runs on processor {} of node (0, 0)", processor);
}

// Not a public API: the router connection words of the mux kernel on `processor` of node {0, 0}, as the device at
// `device` reads them: [router ethernet channel, teardown semaphore id, buffer index semaphore id], the last three
// words of the kernel's runtime args.
std::vector<uint32_t> MuxRouterWordsOnDeviceForTest(
    distributed::MeshWorkload& workload, DataMovementProcessor processor, const distributed::MeshCoordinate& device) {
    const std::vector<uint32_t> args = KernelRuntimeArgsOnDeviceForTest(
        workload, MuxKernelHandleForTest(workload, processor), device, NodeCoord{0, 0});
    return std::vector<uint32_t>(args.end() - 3, args.end());
}

// A V1 fabric mux config with `num_clients` full-size channels and `num_buffers_per_channel` buffers on each, with the
// fabric's channel buffer size, as a Metal 1.0 op creates it for a mux in program-local L1.
tt_fabric::FabricMuxConfig MakeLegacyV1MuxConfigForTest(
    distributed::MeshDevice& mesh_device, uint8_t num_clients, uint8_t num_buffers_per_channel) {
    return tt_fabric::FabricMuxConfig(
        mesh_device,
        num_clients,
        /*num_header_only_channels=*/0,
        num_buffers_per_channel,
        /*num_buffers_header_only_channel=*/0,
        tt_fabric::get_tt_fabric_channel_buffer_size_bytes(mesh_device),
        /*base_l1_address=*/0);
}

// A V2 fabric mux config with `num_clients` channels and `num_buffers_per_channel` buffers on each, with the fabric's
// channel buffer size, as a Metal 1.0 op creates it for a mux in program-local L1.
tt_fabric::FabricMuxV2Config MakeLegacyV2MuxConfigForTest(
    distributed::MeshDevice& mesh_device, uint8_t num_clients, uint8_t num_buffers_per_channel) {
    return tt_fabric::FabricMuxV2Config(
        mesh_device,
        num_clients,
        num_buffers_per_channel,
        tt_fabric::get_tt_fabric_channel_buffer_size_bytes(mesh_device),
        /*base_l1_address=*/0);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxRunsOneKernelOnItsNode) {
    // The runtime runs one kernel of a V1 mux on the mux node.
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction())));
    EXPECT_EQ(KernelsOnNodeForTest(workload, NodeCoord{0, 0}).size(), 1u);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V2MuxRunsTwoKernelsOnItsNode) {
    // The runtime runs two kernels of a V2 mux on the mux node.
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
    // A V1 client's mux args name the node of the termination master that the spec gives.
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

TEST_F(ProgramSpecFabric1DTest, CPU_MuxChannelsFollowKernelOrderThenNodeOrder) {
    // The clients of a mux get its channels in the order of the spec's kernels, then in the order of each kernel's
    // nodes.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    KernelSpec second_client = test_helpers::MakeMinimalGen1DMKernel("second_client", DataMovementProcessor::RISCV_1);
    second_client.advanced_options.fabric_mux_bindings = spec.kernels[0].advanced_options.fabric_mux_bindings;
    spec.kernels.push_back(second_client);
    spec.work_units = {test_helpers::MakeMinimalWorkUnit(
        "work_unit", test_helpers::kFabricMuxClientNodesForTest, {"client", "second_client"})};
    distributed::MeshWorkload workload(fixture_device(), spec);
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    EXPECT_THAT(KernelChannelsForTest(workload, "client"), ElementsAre(0u, 1u, 2u));
    EXPECT_THAT(KernelChannelsForTest(workload, "second_client"), ElementsAre(3u, 4u, 5u));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1ClientArgsCarryBuffersPerClientAndClientCount) {
    // A V1 client's mux args carry the spec's buffers per client and the number of clients of the mux.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(fixture_neighbour_direction());
    mux.num_buffers_per_client = 2;
    distributed::MeshWorkload workload(fixture_device(), MakeSpecWithFabricMuxForTest(mux));
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    const std::vector<uint32_t> args = ClientRuntimeArgsForTest(workload, NodeCoord{1, 0});
    ASSERT_GT(args.size(), kV1NumClientsWordForTest);
    EXPECT_EQ(args.at(kFabricMuxNumBuffersPerClientWordForTest), 2u);
    EXPECT_EQ(args.at(kV1NumClientsWordForTest), 3u);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V2ClientArgsCarryBuffersPerClient) {
    // A V2 client's mux args carry the spec's buffers per client.
    experimental::FabricMuxSpec mux =
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{});
    mux.num_buffers_per_client = 2;
    distributed::MeshWorkload workload(fixture_device(), MakeSpecWithFabricMuxForTest(mux));
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    EXPECT_EQ(ClientRuntimeArgsForTest(workload, NodeCoord{1, 0}).at(kFabricMuxNumBuffersPerClientWordForTest), 2u);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V2MuxNodeSemaphoresAreDistinct) {
    // The semaphores that a V2 mux uses on its node, its router connection's included, are all different.
    distributed::MeshWorkload workload(
        fixture_device(),
        MakeSpecWithFabricMuxForTest(
            MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{})));
    const std::unordered_map<std::string, uint32_t> args =
        KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->named_compile_time_args();
    const std::vector<uint32_t> router_words =
        MuxRouterWordsOnDeviceForTest(workload, DataMovementProcessor::RISCV_0, distributed::MeshCoordinate(0, 0));
    const std::set<uint32_t> ids = {
        args.at("fabric_mux_v2_l1_base_semaphore_id"),
        args.at("fabric_mux_v2_forwarder_ready_sem_id"),
        args.at("fabric_mux_v2_manager_init_done_sem_id"),
        router_words.at(1),
        router_words.at(2)};
    EXPECT_EQ(ids.size(), 5u);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V2ClientReadsTheMapAddressFromTheSemaphoreTheMuxPublishesIn) {
    // A V2 client's mux args name the semaphore in which the mux publishes its map's address.
    distributed::MeshWorkload workload(
        fixture_device(),
        MakeSpecWithFabricMuxForTest(
            MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{})));
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    const std::unordered_map<std::string, uint32_t> mux_args =
        KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->named_compile_time_args();
    EXPECT_EQ(
        ClientRuntimeArgsForTest(workload, NodeCoord{1, 0}).at(kV2L1BaseSemaphoreWordForTest),
        mux_args.at("fabric_mux_v2_l1_base_semaphore_id"));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxCompileArgsMatchLegacyConfigWithTheClientsMapAddressSemaphore) {
    // A V1 mux kernel gets the compile args of a FabricMuxConfig for its clients, placed in caller-reserved L1 with
    // the semaphore that its clients read the map's address from.
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction())));
    workload.get_programs().begin()->second.set_program_run_args(ProgramRunArgs{});
    tt_fabric::FabricMuxConfig legacy =
        MakeLegacyV1MuxConfigForTest(fixture_device(), /*num_clients=*/3, /*num_buffers_per_channel=*/1);
    tt_fabric::detail::Metal2FabricMuxConfigAccess::place_in_caller_reserved_l1(
        legacy, ClientRuntimeArgsForTest(workload, NodeCoord{1, 0}).at(kV1L1BaseSemaphoreWordForTest));
    EXPECT_EQ(
        KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->compile_time_args(),
        legacy.get_fabric_mux_compile_time_args());
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxReservesL1ForItsWholeMap) {
    // The runtime reserves at least the whole map of a V1 mux: its end address in a FabricMuxConfig at base 0.
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction())));
    const size_t legacy_map_end =
        MakeLegacyV1MuxConfigForTest(fixture_device(), /*num_clients=*/3, /*num_buffers_per_channel=*/1)
            .get_memory_map_end_address();
    EXPECT_GE(
        KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->scratchpad_binding_handles().at(0).size_bytes,
        legacy_map_end);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V2MuxReservesL1ForItsWholeMap) {
    // The runtime reserves at least the whole map of a V2 mux: its end address in a FabricMuxV2Config at base 0.
    distributed::MeshWorkload workload(
        fixture_device(),
        MakeSpecWithFabricMuxForTest(
            MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{})));
    const size_t legacy_map_end =
        MakeLegacyV2MuxConfigForTest(fixture_device(), /*num_clients=*/3, /*num_buffers_per_channel=*/1)
            .get_memory_map_end_address();
    EXPECT_GE(
        KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->scratchpad_binding_handles().at(0).size_bytes,
        legacy_map_end);
}

TEST_F(ProgramSpecFabric1DTest, CPU_ScratchpadNeverSharesTheL1ReservationOfAMuxMap) {
    // A shared scratchpad gets its own L1 reservation, even when it has the same name as a fabric mux.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    spec.scratchpads = {ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"mux"},
        .size_per_node = 16,
        .advanced_options = {.allow_instance_multi_binding = true}}};
    spec.kernels[0].scratchpad_bindings = {
        {.scratchpad_spec_name = ScratchpadSpecName{"mux"}, .accessor_name = "scratch"}};
    distributed::MeshWorkload workload(fixture_device(), spec);
    Program& program = workload.get_programs().begin()->second;
    EXPECT_NE(
        program.impl()
            .get_kernel_by_spec_name("client")
            ->scratchpad_binding_handles()
            .at(0)
            .shared_allocation_identifier,
        KernelsOnNodeForTest(workload, NodeCoord{0, 0})
            .at(0)
            ->scratchpad_binding_handles()
            .at(0)
            .shared_allocation_identifier);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxOnLink1MatchesLegacyConnectionArgsOfLink1) {
    // A V1 mux on link 1 ends its runtime args with the args that append_fabric_connection_rt_args gives link 1.
    if (fixture_num_links(fixture_neighbour_direction()) < 2) {
        GTEST_SKIP() << "The mock cluster has one link toward the neighbour";
    }
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(fixture_neighbour_direction());
    mux.link = 1;
    distributed::MeshWorkload workload(fixture_device(), MakeSpecWithFabricMuxForTest(mux));
    const std::vector<uint32_t> mux_args =
        KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->runtime_args(NodeCoord{0, 0});
    const std::vector<uint32_t> legacy = LegacyConnectionArgsForTest(
        fixture_device(), fixture_neighbour_fabric_node_id(), distributed::MeshCoordinate(0, 0), /*link=*/1);
    ASSERT_GE(mux_args.size(), legacy.size());
    EXPECT_EQ(std::vector<uint32_t>(mux_args.end() - legacy.size(), mux_args.end()), legacy);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxKernelUsesTheSpecNoc) {
    // A V1 mux kernel uses the NOC that its spec names.
    experimental::FabricMuxSpecV1Config config = test_helpers::MakeFabricMuxV1ConfigForTest();
    config.noc = NOC::NOC_1;
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction(), config)));
    EXPECT_EQ(
        std::get<DataMovementConfig>(KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->config()).noc, NOC::NOC_1);
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxKernelUsesNoc0WhenTheSpecNamesIt) {
    // A V1 mux kernel uses NOC_0 when its spec names NOC_0.
    experimental::FabricMuxSpecV1Config config = test_helpers::MakeFabricMuxV1ConfigForTest();
    config.noc = NOC::NOC_0;
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction(), config)));
    EXPECT_EQ(
        std::get<DataMovementConfig>(KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->config()).noc, NOC::NOC_0);
}

TEST_F(ProgramSpecFabric2DTest, CPU_MuxKernelGetsTheFabricKernelDefines) {
    // On a 2D fabric, a mux kernel gets the defines that fabric kernels need.
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_fabric_node_id())));
    const std::map<std::string, std::string> fabric_defines =
        fixture_device().impl().metal_context().get_control_plane().get_fabric_kernel_defines();
    EXPECT_THAT(
        KernelsOnNodeForTest(workload, NodeCoord{0, 0}).at(0)->defines(),
        IsSupersetOf(
            std::vector<std::pair<const std::string, std::string>>(fabric_defines.begin(), fabric_defines.end())));
}

TEST_F(ProgramSpecFabric1DTest, CPU_ClientKernelsOfV1AndV2MuxesHashDifferently) {
    // Two client kernels that differ only in the version of their mux compile to different binaries.
    distributed::MeshWorkload v1_workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction())));
    distributed::MeshWorkload v2_workload(
        fixture_device(),
        MakeSpecWithFabricMuxForTest(
            MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{})));
    EXPECT_NE(ClientKernelHashForTest(v1_workload), ClientKernelHashForTest(v2_workload));
}

TEST_F(ProgramSpecFabric1DTest, CPU_ClientKernelsWithDifferentMuxAccessorNamesHashDifferently) {
    // Two client kernels that differ only in the accessor name of their mux binding compile to different binaries.
    ProgramSpec renamed = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    renamed.kernels[0].advanced_options.fabric_mux_bindings[0].accessor_name = "other";
    distributed::MeshWorkload workload(
        fixture_device(), MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction())));
    distributed::MeshWorkload renamed_workload(fixture_device(), renamed);
    EXPECT_NE(ClientKernelHashForTest(workload), ClientKernelHashForTest(renamed_workload));
}

TEST_F(ProgramSpecFabric1DMeshTest, CPU_V1MuxOnTwoDevicesConnectsEachDeviceThroughItsOwnRouter) {
    // On a Program on two devices, the V1 mux of each device connects through the router of that device.
    const distributed::MeshCoordinate first(0, 0);
    const distributed::MeshCoordinate second(0, 1);
    const ProgramSpec spec =
        MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_direction(first, distributed::MeshCoordinate(1, 0))));
    const std::unordered_map<distributed::MeshCoordinateRange, ProgramSpec> specs = {
        {distributed::MeshCoordinateRange(first, second), spec}};
    distributed::MeshWorkload workload(fixture_mesh_device(), specs);
    const uint32_t first_router = LegacyConnectionArgsForTest(
        fixture_mesh_device(), fixture_fabric_node_id(distributed::MeshCoordinate(1, 0)), first)[0];
    const uint32_t second_router = LegacyConnectionArgsForTest(
        fixture_mesh_device(), fixture_fabric_node_id(distributed::MeshCoordinate(1, 1)), second)[0];
    EXPECT_THAT(
        MuxRouterWordsOnDeviceForTest(workload, DataMovementProcessor::RISCV_0, first),
        ElementsAre(first_router, _, _));
    EXPECT_THAT(
        MuxRouterWordsOnDeviceForTest(workload, DataMovementProcessor::RISCV_0, second),
        ElementsAre(second_router, _, _));
}

TEST_F(ProgramSpecFabric1DMeshTest, CPU_V2MuxOnTwoDevicesConnectsEachDeviceThroughItsOwnRouter) {
    // On a Program on two devices, the V2 mux forwarder of each device connects through the router of that device.
    const distributed::MeshCoordinate first(0, 0);
    const distributed::MeshCoordinate second(0, 1);
    const ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(
        fixture_direction(first, distributed::MeshCoordinate(1, 0)), experimental::FabricMuxSpecV2Config{}));
    const std::unordered_map<distributed::MeshCoordinateRange, ProgramSpec> specs = {
        {distributed::MeshCoordinateRange(first, second), spec}};
    distributed::MeshWorkload workload(fixture_mesh_device(), specs);
    const uint32_t first_router = LegacyConnectionArgsForTest(
        fixture_mesh_device(), fixture_fabric_node_id(distributed::MeshCoordinate(1, 0)), first)[0];
    const uint32_t second_router = LegacyConnectionArgsForTest(
        fixture_mesh_device(), fixture_fabric_node_id(distributed::MeshCoordinate(1, 1)), second)[0];
    EXPECT_THAT(
        MuxRouterWordsOnDeviceForTest(workload, DataMovementProcessor::RISCV_0, first),
        ElementsAre(first_router, _, _));
    EXPECT_THAT(
        MuxRouterWordsOnDeviceForTest(workload, DataMovementProcessor::RISCV_0, second),
        ElementsAre(second_router, _, _));
}

TEST_F(ProgramSpecFabric1DMeshTest, CPU_DeviceTargetsConnectTheMuxOfEachDeviceInItsOwnDirection) {
    // On a Program on two devices, the mux of a device in device_targets sends in that device's own direction.
    const distributed::MeshCoordinate first(0, 0);
    const distributed::MeshCoordinate second(0, 1);
    auto mux = MakeFabricMuxForTest(fixture_direction(first, second));
    mux.device_targets = {{second, fixture_direction(second, first)}};
    const std::unordered_map<distributed::MeshCoordinateRange, ProgramSpec> specs = {
        {distributed::MeshCoordinateRange(first, second), MakeSpecWithFabricMuxForTest(std::move(mux))}};
    distributed::MeshWorkload workload(fixture_mesh_device(), specs);
    const uint32_t first_router =
        LegacyConnectionArgsForTest(fixture_mesh_device(), fixture_fabric_node_id(second), first)[0];
    const uint32_t second_router =
        LegacyConnectionArgsForTest(fixture_mesh_device(), fixture_fabric_node_id(first), second)[0];
    EXPECT_THAT(
        MuxRouterWordsOnDeviceForTest(workload, DataMovementProcessor::RISCV_0, first),
        ElementsAre(first_router, _, _));
    EXPECT_THAT(
        MuxRouterWordsOnDeviceForTest(workload, DataMovementProcessor::RISCV_0, second),
        ElementsAre(second_router, _, _));
}

TEST_F(ProgramSpecFabric1DMeshTest, CPU_MuxDeviceTargetOfAnotherKindFails) {
    // The target of a device in device_targets is of the same kind as `target`.
    const distributed::MeshCoordinate first(0, 0);
    const distributed::MeshCoordinate second(0, 1);
    auto mux = MakeFabricMuxForTest(fixture_direction(first, second));
    mux.device_targets = {{second, fixture_fabric_node_id(first)}};
    const ProgramSpec spec = MakeSpecWithFabricMuxForTest(std::move(mux));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_mesh_device(), spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("is not of the same kind as `target`")));
}

}  // namespace
}  // namespace tt::tt_metal
