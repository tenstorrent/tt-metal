// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// H2DSocket and D2HSocket arguments in AdvancedProgramRunArgs::mesh_socket_args: which sockets a Program accepts, and
// the config address that its kernels get.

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
using test_helpers::ProgramRunArgsTestGen1;
using test_helpers::ProgramSpecTestBlackhole;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

constexpr uint32_t kFifoSize = 1024;

// A data-movement kernel "worker" on `node` that binds MeshSocketParameter "socket".
ProgramSpec MakeSpecWithSocketKernelForTest(const NodeCoord& node) {
    ProgramSpec spec{.name = "host_socket_args", .kernels = {test_helpers::MakeMinimalGen1DMKernel("worker")}};
    spec.kernels[0].advanced_options.mesh_socket_bindings = {
        MeshSocketBinding{.mesh_socket_parameter_name = MeshSocketParamName{"socket"}, .accessor_name = "socket"}};
    spec.advanced_options.mesh_socket_parameters = {MeshSocketParameter{.unique_id = MeshSocketParamName{"socket"}}};
    spec.work_units = {test_helpers::MakeMinimalWorkUnit("work_unit", node, {"worker"})};
    return spec;
}

MeshCoreCoord OnFirstDeviceForTest(const CoreCoord& core) { return {MeshCoordinate(0, 0), core}; }

// Not a public API: the config address that the "worker" kernel gets for its socket. The socket binding is the
// kernel's only common runtime arg.
uint32_t SocketAddressOfWorkerKernelForTest(const Program& program) {
    return program.impl().get_kernel_by_spec_name("worker")->common_runtime_args().at(0);
}

TEST_F(ProgramRunArgsTestGen1, CPU_H2DSocketArgumentGivesTheKernelItsConfigAddress) {
    // A kernel that binds a socket parameter gets the config address of the H2DSocket supplied for it.
    H2DSocket socket(mesh_device_, OnFirstDeviceForTest({0, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}));
    ProgramRunArgs run_args;
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(socket)}};
    program.set_program_run_args(run_args);
    EXPECT_EQ(SocketAddressOfWorkerKernelForTest(program), socket.get_config_buffer_address());
}

TEST_F(ProgramRunArgsTestGen1, CPU_D2HSocketArgumentGivesTheKernelItsConfigAddress) {
    // A kernel that binds a socket parameter gets the config address of the D2HSocket supplied for it.
    D2HSocket socket(mesh_device_, OnFirstDeviceForTest({0, 0}), kFifoSize);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}));
    ProgramRunArgs run_args;
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(socket)}};
    program.set_program_run_args(run_args);
    EXPECT_EQ(SocketAddressOfWorkerKernelForTest(program), socket.get_config_buffer_address());
}

TEST_F(ProgramRunArgsTestGen1, CPU_UpdateProgramRunArgsSwitchesToAnotherHostSocket) {
    // After update_program_run_args supplies a second H2DSocket, the kernel gets the second socket's config address.
    H2DSocket first(mesh_device_, OnFirstDeviceForTest({0, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    H2DSocket second(mesh_device_, OnFirstDeviceForTest({0, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}));
    ProgramRunArgs run_args;
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(first)}};
    program.set_program_run_args(run_args);
    ProgramRunArgs update;
    update.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(second)}};
    program.update_program_run_args(update);
    EXPECT_EQ(SocketAddressOfWorkerKernelForTest(program), second.get_config_buffer_address());
}

TEST_F(ProgramRunArgsTestGen1, CPU_H2DSocketWhoseEndpointIsNotOnTheKernelNodeFails) {
    // set_program_run_args rejects an H2DSocket whose endpoint core is not the node of the kernel that binds it.
    H2DSocket socket(mesh_device_, OnFirstDeviceForTest({1, 0}), BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}));
    ProgramRunArgs run_args;
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is not an endpoint core of the supplied H2DSocket")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_D2HSocketWhoseEndpointIsNotOnTheKernelNodeFails) {
    // set_program_run_args rejects a D2HSocket whose endpoint core is not the node of the kernel that binds it.
    D2HSocket socket(mesh_device_, OnFirstDeviceForTest({1, 0}), kFifoSize);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}));
    ProgramRunArgs run_args;
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is not an endpoint core of the supplied D2HSocket")));
}

TEST_F(ProgramRunArgsTestGen1, CPU_HostSocketOnAnotherMeshDeviceFails) {
    // set_program_run_args rejects a host socket that was created on a different MeshDevice than the Program.
    std::shared_ptr<distributed::MeshDevice> submesh = mesh_device_->create_submesh(distributed::MeshShape{1, 1});
    D2HSocket socket(submesh, OnFirstDeviceForTest({0, 0}), kFifoSize);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}));
    ProgramRunArgs run_args;
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("the supplied D2HSocket was created on a different MeshDevice")));
}

TEST_F(ProgramSpecTestBlackhole, CPU_H2DSocketWithDramEndpointFails) {
    // set_program_run_args rejects an H2DSocket that ends on a DRAM core, also when the core has the coordinates of the
    // kernel's node.
    std::unique_ptr<H2DSocket> socket = detail::create_h2d_socket_for_dram_recv(
        mesh_device_,
        OnFirstDeviceForTest({0, 0}),
        kFifoSize,
        /*config_l1_local_addr=*/0x10000,
        /*data_l1_local_addr=*/0x11000,
        /*dram_l1_noc_offset=*/0);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{0, 0}));
    ProgramRunArgs run_args;
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(*socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("the endpoint of the supplied H2DSocket is not a Tensix core")));
}

TEST_F(ProgramSpecTestBlackhole, CPU_D2HSocketWithEthernetEndpointFails) {
    // set_program_run_args rejects a D2HSocket that starts on an Ethernet core, also when the core has the coordinates
    // of the kernel's node.
    const D2HSocket::ExternalConfigBuffer ethernet_config{
        .address = 0x10000, .sender_core_type = HalProgrammableCoreType::ACTIVE_ETH};
    D2HSocket socket(mesh_device_, OnFirstDeviceForTest({1, 1}), kFifoSize, ethernet_config);
    Program program(*mesh_device_, MakeSpecWithSocketKernelForTest(NodeCoord{1, 1}));
    ProgramRunArgs run_args;
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(socket)}};
    EXPECT_THAT(
        [&] { program.set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("the endpoint of the supplied D2HSocket is not a Tensix core")));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
