// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Structural invariants of ProgramAdvancedOptions::fabric_muxes: who binds each mux, which nodes a mux takes from the
// Program, how many clients and buffers a mux has, which client is the termination master of a V1 mux, the target and
// link of a mux in each fabric mode, and how a mux shares the links of a device with the Program's fabric connections.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "metal2_host_api/test_helpers/fabric_mock_fixture.hpp"

namespace tt::tt_metal {
namespace {

using test_helpers::MakeFabricConnectionForTest;
using test_helpers::MakeFabricMuxForTest;
using test_helpers::MakeSpecWithFabricMuxForTest;
using test_helpers::ProgramSpecFabric1DTest;
using test_helpers::ProgramSpecFabric2DTest;
using test_helpers::ProgramSpecFabricDisabledTest;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

TEST_F(ProgramSpecFabric1DTest, CPU_UnboundFabricMuxFails) {
    // Each fabric mux has at least one client kernel.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    spec.kernels[0].advanced_options.fabric_mux_bindings.clear();
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricMuxSpec 'mux' is defined but not bound by any kernel")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_BindingToUndefinedFabricMuxFails) {
    // A kernel binds only a fabric mux that the ProgramSpec defines.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    spec.kernels[0].advanced_options.fabric_mux_bindings[0].fabric_mux_spec_name = experimental::FabricMuxSpecName{"x"};
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Kernel 'client' binds FabricMuxSpec 'x', which is not defined")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_TwoFabricMuxesWithOneNameFail) {
    // Each fabric mux of a ProgramSpec has its own name.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    experimental::FabricMuxSpec second = spec.advanced_options.fabric_muxes[0];
    second.node = NodeCoord{0, 1};
    spec.advanced_options.fabric_muxes.push_back(second);
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricMuxSpec 'mux' is defined more than once")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_ComputeKernelBindingFabricMuxFails) {
    // Only data-movement kernels are fabric mux clients.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    KernelSpec compute = test_helpers::MakeMinimalGen1ComputeKernel("client");
    compute.advanced_options.fabric_mux_bindings = spec.kernels[0].advanced_options.fabric_mux_bindings;
    spec.kernels = {compute};
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("only data-movement kernels can bind a FabricMuxSpec")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_TwoFabricMuxBindingsWithOneAccessorNameFail) {
    // The fabric mux bindings of a kernel have distinct accessor names.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    experimental::FabricMuxSpec second = spec.advanced_options.fabric_muxes[0];
    second.unique_id = experimental::FabricMuxSpecName{"other"};
    second.node = NodeCoord{0, 1};
    spec.advanced_options.fabric_muxes.push_back(second);
    spec.kernels[0].advanced_options.fabric_mux_bindings.push_back(
        experimental::FabricMuxBinding{.fabric_mux_spec_name = second.unique_id, .accessor_name = "mux"});
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Kernel 'client' has duplicate fabric mux accessor_name 'mux'")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_KernelBindingOneFabricMuxTwiceFails) {
    // A kernel binds a fabric mux at most once.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    spec.kernels[0].advanced_options.fabric_mux_bindings.push_back(experimental::FabricMuxBinding{
        .fabric_mux_spec_name = experimental::FabricMuxSpecName{"mux"}, .accessor_name = "other"});
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Kernel 'client' binds FabricMuxSpec 'mux' more than once")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricMuxAccessorNameThatIsNotAnIdentifierFails) {
    // The accessor name of a fabric mux binding is a valid C++ identifier.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    spec.kernels[0].advanced_options.fabric_mux_bindings[0].accessor_name = "to-receiver";
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(
            HasSubstr("fabric mux accessor_name 'to-receiver' must be a valid C++ identifier")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_KernelOnFabricMuxNodeFails) {
    // The Program runs none of its own kernels on a mux node.
    ProgramSpec spec =
        MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()), NodeRange({0, 0}, {1, 0}));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(
            AllOf(HasSubstr("FabricMuxSpec 'mux' runs on node"), HasSubstr("kernel 'client'"))));
}

TEST_F(ProgramSpecFabric1DTest, CPU_SemaphoreOnFabricMuxNodeFails) {
    // The Program places none of its own semaphores on a mux node.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    spec.semaphores = {SemaphoreSpec{.unique_id = SemaphoreSpecName{"sem"}, .target_nodes = NodeRange({0, 0}, {1, 0})}};
    spec.kernels[0].semaphore_bindings = {
        SemaphoreBinding{.semaphore_spec_name = SemaphoreSpecName{"sem"}, .accessor_name = "sem"}};
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(
            AllOf(HasSubstr("FabricMuxSpec 'mux' runs on node"), HasSubstr("semaphore 'sem'"))));
}

TEST_F(ProgramSpecFabric1DTest, CPU_TwoFabricMuxesOnOneNodeFail) {
    // Each fabric mux runs on a node of its own.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    experimental::FabricMuxSpec second = spec.advanced_options.fabric_muxes[0];
    second.unique_id = experimental::FabricMuxSpecName{"other"};
    second.link = 1;
    spec.advanced_options.fabric_muxes.push_back(second);
    spec.kernels[0].advanced_options.fabric_mux_bindings.push_back(
        experimental::FabricMuxBinding{.fabric_mux_spec_name = second.unique_id, .accessor_name = "other"});
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricMuxSpecs 'mux' and 'other' run on the same node")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricMuxOnNodeOutsideComputeGridFails) {
    // A fabric mux runs on a node of the compute grid.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(fixture_neighbour_direction());
    mux.node = NodeCoord{fixture_device().compute_with_storage_grid_size().x, 0};
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(mux);
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricMuxSpec 'mux' targets node")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V2FabricMuxWith65ClientsFails) {
    // A V2 mux has at most 64 clients; each node of each client kernel is one client.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{}));
    KernelSpec second_client = test_helpers::MakeMinimalGen1DMKernel("second_client", DataMovementProcessor::RISCV_1);
    second_client.advanced_options.fabric_mux_bindings = spec.kernels[0].advanced_options.fabric_mux_bindings;
    spec.kernels.push_back(second_client);
    spec.work_units = {
        test_helpers::MakeMinimalWorkUnit("work_unit", NodeRange({0, 1}, {7, 4}), {"client", "second_client"}),
        test_helpers::MakeMinimalWorkUnit("extra_client", NodeCoord{1, 0}, {"client"})};
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricMuxSpec 'mux' has 65 clients, but a V2 fabric mux")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V2FabricMuxWith64ClientsIsAccepted) {
    // A V2 mux accepts 64 clients, its maximum.
    const NodeRange client_nodes({0, 1}, {7, 4});
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{}), client_nodes);
    KernelSpec second_client = test_helpers::MakeMinimalGen1DMKernel("second_client", DataMovementProcessor::RISCV_1);
    second_client.advanced_options.fabric_mux_bindings = spec.kernels[0].advanced_options.fabric_mux_bindings;
    spec.kernels.push_back(second_client);
    spec.work_units = {test_helpers::MakeMinimalWorkUnit("work_unit", client_nodes, {"client", "second_client"})};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1FabricMuxWith65ClientsFails) {
    // A V1 mux has at most 64 clients; each node of each client kernel is one client.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    KernelSpec second_client = test_helpers::MakeMinimalGen1DMKernel("second_client", DataMovementProcessor::RISCV_1);
    second_client.advanced_options.fabric_mux_bindings = spec.kernels[0].advanced_options.fabric_mux_bindings;
    spec.kernels.push_back(second_client);
    spec.work_units = {
        test_helpers::MakeMinimalWorkUnit("work_unit", NodeRange({0, 1}, {7, 4}), {"client", "second_client"}),
        test_helpers::MakeMinimalWorkUnit("extra_client", NodeCoord{1, 0}, {"client"})};
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricMuxSpec 'mux' has 65 clients, but a V1 fabric mux")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1FabricMuxWith64ClientsIsAccepted) {
    // A V1 mux accepts 64 clients, its maximum.
    const NodeRange client_nodes({0, 1}, {7, 4});
    const experimental::FabricMuxSpecV1Config config{
        .termination_master = {.kernel = KernelSpecName{"client"}, .node = NodeCoord{0, 1}}};
    ProgramSpec spec =
        MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction(), config), client_nodes);
    KernelSpec second_client = test_helpers::MakeMinimalGen1DMKernel("second_client", DataMovementProcessor::RISCV_1);
    second_client.advanced_options.fabric_mux_bindings = spec.kernels[0].advanced_options.fabric_mux_bindings;
    spec.kernels.push_back(second_client);
    spec.work_units = {test_helpers::MakeMinimalWorkUnit("work_unit", client_nodes, {"client", "second_client"})};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricMuxWithZeroBuffersPerClientFails) {
    // A fabric mux has at least one buffer per client.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(fixture_neighbour_direction());
    mux.num_buffers_per_client = 0;
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(mux);
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("FabricMuxSpec 'mux' has 0 buffers per client")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1TerminationMasterInKernelThatDoesNotBindTheMuxFails) {
    // The kernel of a V1 mux's termination master binds the mux.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(
        fixture_neighbour_direction(),
        experimental::FabricMuxSpecV1Config{
            .termination_master = {.kernel = KernelSpecName{"other"}, .node = NodeCoord{1, 0}}});
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(mux);
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(
            HasSubstr("FabricMuxSpec 'mux' has termination master kernel 'other', which does not bind the mux")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_V1TerminationMasterOutsideItsKernelNodesFails) {
    // The node of a V1 mux's termination master is a node of its kernel.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(
        fixture_neighbour_direction(),
        experimental::FabricMuxSpecV1Config{
            .termination_master = {.kernel = KernelSpecName{"client"}, .node = NodeCoord{5, 5}}});
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(mux);
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(AllOf(
            HasSubstr("FabricMuxSpec 'mux' has termination master node"),
            HasSubstr("which is not a node of kernel 'client'"))));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricMuxTargetWithoutNeighbourFails) {
    // A mux's direction target has a fabric neighbour.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_direction_without_neighbour()));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(
            AllOf(HasSubstr("FabricMuxSpec 'mux'"), HasSubstr("has no fabric neighbour in direction"))));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricMuxOnLinkPastTheLastLinkFails) {
    // A mux uses a link that its target direction has.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(fixture_neighbour_direction());
    mux.link = fixture_num_links(fixture_neighbour_direction());
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(mux);
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(
            AllOf(HasSubstr("FabricMuxSpec 'mux'"), HasSubstr("uses link " + std::to_string(mux.link)))));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricMuxWithPeerTargetOn1DFabricFails) {
    // On a 1D fabric, a mux names its target as a routing direction.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_fabric_node_id()));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(
            HasSubstr("FabricMuxSpec 'mux' has a peer target, but the fabric is not in a 2D mode")));
}

TEST_F(ProgramSpecFabric2DTest, CPU_FabricMuxWithDirectionTargetOn2DFabricFails) {
    // On a 2D fabric, a mux names its target as a peer fabric node.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(
            HasSubstr("FabricMuxSpec 'mux' has a direction target, but the fabric is not in a 1D mode")));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricMuxAndFabricConnectionOnOneLinkFail) {
    // A mux and a fabric connection of the Program do not use one (direction, link) of a device.
    ProgramSpec spec =
        MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()), NodeCoord{1, 0});
    experimental::FabricConnectionsSpec connection =
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{fixture_neighbour_direction()});
    connection.links = {{NodeCoord{1, 0}, 0}};
    spec.kernels[0].advanced_options.fabric_connection_bindings = {experimental::FabricConnectionBinding{
        .fabric_connections_spec_name = connection.unique_id, .accessor_name = "conn"}};
    spec.advanced_options.fabric_connections = {connection};
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(
            AllOf(HasSubstr("FabricMuxSpec 'mux'"), HasSubstr("is used by more than one fabric connection"))));
}

TEST_F(ProgramSpecFabric1DTest, CPU_FabricMuxAndFabricConnectionOnOneLinkWithCheckDisabledAreAccepted) {
    // With the exclusive link check off, a mux and a fabric connection may use one (direction, link) of a device.
    ProgramSpec spec =
        MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()), NodeCoord{1, 0});
    experimental::FabricConnectionsSpec connection =
        MakeFabricConnectionForTest(experimental::Fabric1DTargets{fixture_neighbour_direction()});
    connection.links = {{NodeCoord{1, 0}, 0}};
    spec.kernels[0].advanced_options.fabric_connection_bindings = {experimental::FabricConnectionBinding{
        .fabric_connections_spec_name = connection.unique_id, .accessor_name = "conn"}};
    spec.advanced_options.fabric_connections = {connection};
    spec.advanced_options.fabric_connection_options.disable_exclusive_fabric_link_check = true;
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

TEST_F(ProgramSpecFabricDisabledTest, CPU_FabricMuxWithFabricDisabledFails) {
    // A Program with a fabric mux needs the fabric.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(tt_fabric::RoutingDirection::E));
    EXPECT_THAT(
        [&] { distributed::MeshWorkload(fixture_device(), spec); },
        ThrowsMessage<std::runtime_error>(HasSubstr("A Program with fabric muxes needs the fabric to be enabled")));
}

}  // namespace
}  // namespace tt::tt_metal
