// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT-compile smoke tests for host-device socket bindings (mock Wormhole): a data-movement kernel builds socket
// interfaces from host_device_socket::<accessor> tokens, also next to mesh_socket::<accessor> tokens.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <vector>

#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using distributed::H2DMode;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;

constexpr const char* kEchoSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"

void kernel_main() {
    SocketReceiverInterface from_host = create_receiver_socket_interface(host_device_socket::in);
    SocketSenderInterface to_host = create_sender_socket_interface(host_device_socket::out);
    set_receiver_socket_page_size(from_host, 64);
    set_sender_socket_page_size(to_host, 64);
    update_socket_config(from_host);
    update_socket_config(to_host);
}
)";

// Receives from a MeshSocket and sends to the host. Both sockets have the accessor name "socket".
constexpr const char* kMeshToHostSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"

void kernel_main() {
    SocketReceiverInterface from_mesh = create_receiver_socket_interface(mesh_socket::socket);
    SocketSenderInterface to_host = create_sender_socket_interface(host_device_socket::socket);
    update_socket_config(from_mesh);
    update_socket_config(to_host);
}
)";

constexpr const char* kReceiveSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"

void kernel_main() {
    SocketReceiverInterface socket = create_receiver_socket_interface(host_device_socket::socket);
    update_socket_config(socket);
}
)";

constexpr const char* kSendSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"

void kernel_main() {
    SocketSenderInterface socket = create_sender_socket_interface(host_device_socket::socket);
    update_socket_config(socket);
}
)";

// A data-movement kernel with the code `source` that binds a host-device socket of type `type` as
// host_device_socket::socket.
ProgramSpec MakeSpecWithSocketKernelForTest(const char* source, decltype(HostDeviceSocketParameter::type) type) {
    KernelSpec kernel = MakeMinimalGen1DMKernel("kernel");
    kernel.source = KernelSpec::SourceCode{source};
    kernel.advanced_options.host_device_socket_bindings = {
        {.host_device_socket_parameter_name = HostDeviceSocketParamName{"socket"}, .accessor_name = "socket"}};
    ProgramSpec spec{.name = "host_device_socket_type", .kernels = {kernel}};
    spec.advanced_options.host_device_socket_parameters = {
        {.unique_id = HostDeviceSocketParamName{"socket"}, .type = type}};
    spec.work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"kernel"})};
    return spec;
}

TEST_F(ProgramSpecTestGen1, CPU_HostDeviceSocketBindingJITSmoke) {
    // A kernel that builds its socket interfaces from host_device_socket:: tokens compiles.
    KernelSpec echo = MakeMinimalGen1DMKernel("echo");
    echo.source = KernelSpec::SourceCode{kEchoSource};
    echo.advanced_options.host_device_socket_bindings = {
        {.host_device_socket_parameter_name = HostDeviceSocketParamName{"in"}, .accessor_name = "in"},
        {.host_device_socket_parameter_name = HostDeviceSocketParamName{"out"}, .accessor_name = "out"}};
    ProgramSpec spec{.name = "host_device_socket_smoke", .kernels = {echo}};
    spec.advanced_options.host_device_socket_parameters = {
        {.unique_id = HostDeviceSocketParamName{"in"}, .type = HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH}},
        {.unique_id = HostDeviceSocketParamName{"out"}, .type = HostDeviceSocketParameter::D2H{}}};
    spec.work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"echo"})};
    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_MeshSocketAndHostDeviceSocketInOneKernelJITSmoke) {
    // One kernel can use a MeshSocket and a host-device socket that have the same parameter name and accessor name.
    KernelSpec bridge = MakeMinimalGen1DMKernel("bridge");
    bridge.source = KernelSpec::SourceCode{kMeshToHostSource};
    bridge.advanced_options.mesh_socket_bindings = {
        {.mesh_socket_parameter_name = MeshSocketParamName{"socket"}, .accessor_name = "socket"}};
    bridge.advanced_options.host_device_socket_bindings = {
        {.host_device_socket_parameter_name = HostDeviceSocketParamName{"socket"}, .accessor_name = "socket"}};
    ProgramSpec spec{.name = "mesh_to_host_smoke", .kernels = {bridge}};
    spec.advanced_options.mesh_socket_parameters = {{.unique_id = MeshSocketParamName{"socket"}}};
    spec.advanced_options.host_device_socket_parameters = {
        {.unique_id = HostDeviceSocketParamName{"socket"}, .type = HostDeviceSocketParameter::D2H{}}};
    spec.work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"bridge"})};
    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

TEST_F(ProgramSpecTestGen1, CPU_ReceiverKernelCompilesOnlyForAnH2DSocket) {
    // A kernel that receives from a host-device socket compiles for an H2DSocket, and does not compile for a D2HSocket.
    const ProgramSpec h2d =
        MakeSpecWithSocketKernelForTest(kReceiveSource, HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH});
    const ProgramSpec d2h = MakeSpecWithSocketKernelForTest(kReceiveSource, HostDeviceSocketParameter::D2H{});
    EXPECT_NO_THROW(Program(*mesh_device_, h2d));
    EXPECT_ANY_THROW(Program(*mesh_device_, d2h));
}

TEST_F(ProgramSpecTestGen1, CPU_SenderKernelCompilesOnlyForAD2HSocket) {
    // A kernel that sends to a host-device socket compiles for a D2HSocket, and does not compile for an H2DSocket.
    const ProgramSpec d2h = MakeSpecWithSocketKernelForTest(kSendSource, HostDeviceSocketParameter::D2H{});
    const ProgramSpec h2d =
        MakeSpecWithSocketKernelForTest(kSendSource, HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH});
    EXPECT_NO_THROW(Program(*mesh_device_, d2h));
    EXPECT_ANY_THROW(Program(*mesh_device_, h2d));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
