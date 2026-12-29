// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// H2DSocket and D2HSocket arguments in AdvancedProgramRunArgs::host_device_socket_args: which sockets a Program
// accepts, and the config address that its kernels get.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/buffers/h2d_socket_internal.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"

namespace tt::tt_metal::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using distributed::D2HSocket;
using distributed::H2DMode;
using distributed::H2DSocket;
using distributed::MeshCoordinate;
using distributed::MeshCoreCoord;
using distributed::MeshSocket;
using test_helpers::ProgramRunArgsTestGen1;
using test_helpers::ProgramSpecTestBlackhole;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

constexpr uint32_t kFifoSize = 1024;

// A data-movement kernel "worker" on `node` that binds HostDeviceSocketParameter "socket" of type `type`.
ProgramSpec MakeSpecWithSocketKernelForTest(const NodeCoord& node, decltype(HostDeviceSocketParameter::type) type) {
    ProgramSpec spec{.name = "host_device_socket_args", .kernels = {test_helpers::MakeMinimalGen1DMKernel("worker")}};
    spec.kernels[0].advanced_options.host_device_socket_bindings = {HostDeviceSocketBinding{
        .host_device_socket_parameter_name = HostDeviceSocketParamName{"socket"}, .accessor_name = "socket"}};
    spec.advanced_options.host_device_socket_parameters = {
        HostDeviceSocketParameter{.unique_id = HostDeviceSocketParamName{"socket"}, .type = type}};
    spec.work_units = {test_helpers::MakeMinimalWorkUnit("work_unit", node, {"worker"})};
    return spec;
}

// The same kernel, which also binds MeshSocketParameter "socket".
ProgramSpec MakeSpecWithBothSocketTypesForTest(const NodeCoord& node, decltype(HostDeviceSocketParameter::type) type) {
    ProgramSpec spec = MakeSpecWithSocketKernelForTest(node, type);
    spec.kernels[0].advanced_options.mesh_socket_bindings = {
        MeshSocketBinding{.mesh_socket_parameter_name = MeshSocketParamName{"socket"}, .accessor_name = "socket"}};
    spec.advanced_options.mesh_socket_parameters = {MeshSocketParameter{.unique_id = MeshSocketParamName{"socket"}}};
    return spec;
}

MeshCoreCoord OnFirstDeviceForTest(const CoreCoord& core) { return {MeshCoordinate(0, 0), core}; }

// Not a public API: an H2DSocket in HOST_PUSH mode that ends on DRAM core `core`.
std::unique_ptr<H2DSocket> CreateSocketToDramForTest(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const MeshCoreCoord& core) {
    return detail::create_h2d_socket_for_dram_recv(
        mesh_device,
        core,
        kFifoSize,
        /*config_l1_local_addr=*/0x10000,
        /*data_l1_local_addr=*/0x11000,
        /*dram_l1_noc_offset=*/0);
}

// Not a public API: the config address that the "worker" kernel gets for its socket. The socket binding is the
// kernel's only common runtime arg.
uint32_t SocketAddressOfWorkerKernelForTest(const Program& program) {
    return program.impl().get_kernel_by_spec_name("worker")->common_runtime_args().at(0);
}

TEST_F(ProgramRunArgsTestGen1, CPU_H2DSocketArgumentGivesTheKernelItsConfigAddress) {
    // A kernel that binds a socket parameter gets the config address of the H2DSocket supplied for it.
    H2DSocket socket(mesh_device_, OnFirstDeviceForTest({0, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    Program program(
        *mesh_device_,
        MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(socket)}};
    program.set_program_run_args(run_args);
    EXPECT_EQ(SocketAddressOfWorkerKernelForTest(program), socket.get_config_buffer_address());
}

TEST_F(ProgramRunArgsTestGen1, CPU_D2HSocketArgumentGivesTheKernelItsConfigAddress) {
    // A kernel that binds a socket parameter gets the config address of the D2HSocket supplied for it.
    D2HSocket socket(mesh_device_, OnFirstDeviceForTest({0, 0}), kFifoSize);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::D2H{}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(socket)}};
    program.set_program_run_args(run_args);
    EXPECT_EQ(SocketAddressOfWorkerKernelForTest(program), socket.get_config_buffer_address());
}

TEST_F(ProgramRunArgsTestGen1, CPU_UpdateProgramRunArgsSwitchesToAnotherHostDeviceSocket) {
    // After update_program_run_args supplies a second H2DSocket, the kernel gets the second socket's config address.
    H2DSocket first(mesh_device_, OnFirstDeviceForTest({0, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    H2DSocket second(mesh_device_, OnFirstDeviceForTest({0, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    Program program(
        *mesh_device_,
        MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(first)}};
    program.set_program_run_args(run_args);
    ProgramRunArgs update;
    update.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(second)}};
    program.update_program_run_args(update);
    EXPECT_EQ(SocketAddressOfWorkerKernelForTest(program), second.get_config_buffer_address());
}

TEST_F(ProgramRunArgsTestGen1, CPU_D2HSocketForH2DParameterFails) {
    // set_program_run_args rejects a D2HSocket for a parameter that declares an H2DSocket.
    D2HSocket socket(mesh_device_, OnFirstDeviceForTest({0, 0}), kFifoSize);
    Program program(
        *mesh_device_,
        MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("supplies a D2HSocket, but the parameter declares an H2DSocket")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_H2DSocketInAnotherModeThanDeclaredFails) {
    // set_program_run_args rejects an H2DSocket whose H2DMode is not the mode that the parameter declares.
    H2DSocket socket(mesh_device_, OnFirstDeviceForTest({0, 0}), BufferType::L1, kFifoSize, H2DMode::DEVICE_PULL);
    Program program(
        *mesh_device_,
        MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(
            HasSubstr("supplies an H2DSocket in mode DEVICE_PULL, but the parameter declares mode HOST_PUSH")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_UpdateProgramRunArgsWithAnotherSocketTypeFails) {
    // update_program_run_args rejects a socket whose type is not the type that the parameter declares.
    D2HSocket declared_type(mesh_device_, OnFirstDeviceForTest({0, 0}), kFifoSize);
    H2DSocket other_type(mesh_device_, OnFirstDeviceForTest({0, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::D2H{}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {
        {HostDeviceSocketParamName{"socket"}, std::cref(declared_type)}};
    program.set_program_run_args(run_args);
    ProgramRunArgs update;
    update.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(other_type)}};
    EXPECT_THAT(
        [&] { program.update_program_run_args(update); },
        ThrowsMessage<std::runtime_error>(HasSubstr("supplies an H2DSocket, but the parameter declares a D2HSocket")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_H2DSocketWhoseEndpointIsNotOnTheKernelNodeFails) {
    // set_program_run_args rejects an H2DSocket whose endpoint core is not the node of the kernel that binds it.
    H2DSocket socket(mesh_device_, OnFirstDeviceForTest({1, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    Program program(
        *mesh_device_,
        MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is not an endpoint core of the supplied HostDeviceSocket")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_D2HSocketWhoseEndpointIsNotOnTheKernelNodeFails) {
    // set_program_run_args rejects a D2HSocket whose endpoint core is not the node of the kernel that binds it.
    D2HSocket socket(mesh_device_, OnFirstDeviceForTest({1, 0}), kFifoSize);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::D2H{}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is not an endpoint core of the supplied HostDeviceSocket")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_HostDeviceSocketOnAnotherMeshDeviceFails) {
    // set_program_run_args rejects a host-device socket that was created on a different MeshDevice than the Program.
    std::shared_ptr<distributed::MeshDevice> submesh = mesh_device_->create_submesh(distributed::MeshShape{1, 1});
    D2HSocket socket(submesh, OnFirstDeviceForTest({0, 0}), kFifoSize);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::D2H{}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("supplies a HostDeviceSocket created on a different MeshDevice")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_KernelWithBothSocketTypesGetsBothConfigAddresses) {
    // A kernel that binds a MeshSocket and a host-device socket gets the config address of each one.
    const distributed::SocketConfig mesh_socket_config(
        {distributed::SocketConnection(OnFirstDeviceForTest({1, 0}), OnFirstDeviceForTest({0, 0}))},
        distributed::SocketMemoryConfig(BufferType::L1, kFifoSize));
    auto [sender, receiver] = MeshSocket::create_socket_pair(mesh_device_, mesh_device_, mesh_socket_config);
    D2HSocket to_host(mesh_device_, OnFirstDeviceForTest({0, 0}), kFifoSize);
    Program program(
        *mesh_device_, MakeSpecWithBothSocketTypesForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::D2H{}));
    ProgramRunArgs run_args;
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(receiver)}};
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(to_host)}};
    program.set_program_run_args(run_args);
    EXPECT_THAT(
        program.impl().get_kernel_by_spec_name("worker")->common_runtime_args(),
        ::testing::ElementsAre(receiver.get_config_buffer_address(), to_host.get_config_buffer_address()));
}

TEST_F(ProgramRunArgsTestGen1, CPU_HostDeviceSocketWithoutArgumentFails) {
    // set_program_run_args needs a socket for each HostDeviceSocketParameter of the Program.
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::D2H{}));
    EXPECT_THAT(
        [&] { program.set_program_run_args(ProgramRunArgs{}); },
        ThrowsMessage<std::runtime_error>(HasSubstr("HostDeviceSocketParameter 'socket' is declared in the Program but "
                                                    "has no HostDeviceSocketArgument entry")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_HostDeviceSocketForUnknownParameterFails) {
    // set_program_run_args rejects a socket for a parameter that the Program does not declare.
    D2HSocket socket(mesh_device_, OnFirstDeviceForTest({0, 0}), kFifoSize);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::D2H{}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {
        {HostDeviceSocketParamName{"socket"}, std::cref(socket)},
        {HostDeviceSocketParamName{"missing"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("references unknown HostDeviceSocketParameter 'missing'")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_MergeProgramRunArgsKeepsTheHostDeviceSocketsOfBoth) {
    // MergeProgramRunArgs combines the host-device sockets of two run args.
    H2DSocket from_host(mesh_device_, OnFirstDeviceForTest({0, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    D2HSocket to_host(mesh_device_, OnFirstDeviceForTest({0, 0}), kFifoSize);
    ProgramRunArgs first;
    first.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"from_host"}, std::cref(from_host)}};
    ProgramRunArgs second;
    second.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"to_host"}, std::cref(to_host)}};
    const ProgramRunArgs merged = MergeProgramRunArgs(first, std::vector<ProgramRunArgs>{second});
    EXPECT_TRUE(merged.advanced_options.host_device_socket_args.contains(HostDeviceSocketParamName{"from_host"}));
    EXPECT_TRUE(merged.advanced_options.host_device_socket_args.contains(HostDeviceSocketParamName{"to_host"}));
}

TEST_F(ProgramRunArgsTestGen1, CPU_MergeProgramRunArgsRejectsTheSameHostDeviceSocketParameterTwice) {
    // MergeProgramRunArgs rejects two run args that both supply a socket for one parameter.
    D2HSocket socket(mesh_device_, OnFirstDeviceForTest({0, 0}), kFifoSize);
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { MergeProgramRunArgs(run_args, std::vector<ProgramRunArgs>{run_args}); },
        ThrowsMessage<std::runtime_error>(
            HasSubstr("HostDeviceSocketParameter 'socket' is specified in more than one ProgramRunArgs")));
}

TEST_F(ProgramSpecTestBlackhole, CPU_H2DSocketWithDramEndpointFails) {
    // set_program_run_args rejects an H2DSocket that ends on a DRAM core with the coordinates of the kernel's node.
    std::unique_ptr<H2DSocket> socket = CreateSocketToDramForTest(mesh_device_, OnFirstDeviceForTest({0, 0}));
    Program program(
        *mesh_device_,
        MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}, HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(*socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("supplies a socket whose endpoint is not a Tensix core")));
}

TEST_F(ProgramSpecTestBlackhole, CPU_D2HSocketWithEthernetEndpointFails) {
    // set_program_run_args rejects a D2HSocket that starts on an Ethernet core, also when the core has the coordinates
    // of the kernel's node.
    const D2HSocket::ExternalConfigBuffer ethernet_config{
        .address = 0x10000, .sender_core_type = HalProgrammableCoreType::ACTIVE_ETH};
    D2HSocket socket(mesh_device_, OnFirstDeviceForTest({1, 1}), kFifoSize, ethernet_config);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{1, 1}, HostDeviceSocketParameter::D2H{}));
    ProgramRunArgs run_args;
    run_args.advanced_options.host_device_socket_args = {{HostDeviceSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("supplies a socket whose endpoint is not a Tensix core")));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
