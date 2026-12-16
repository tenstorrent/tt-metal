// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT-compile smoke test for MeshSocket bindings (mock Wormhole): a data-movement kernel builds a sender and a receiver
// socket interface from mesh_socket::<accessor> tokens.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;

constexpr const char* kForwarderSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"

void kernel_main() {
    SocketReceiverInterface in_socket = create_receiver_socket_interface(mesh_socket::in);
    SocketSenderInterface out_socket = create_sender_socket_interface(mesh_socket::out);
    set_receiver_socket_page_size(in_socket, 64);
    set_sender_socket_page_size(out_socket, 64);
    update_socket_config(in_socket);
    update_socket_config(out_socket);
}
)";

TEST_F(ProgramSpecTestGen1, CPU_MeshSocketBindingJITSmoke) {
    // A kernel that builds its socket interfaces from mesh_socket:: tokens compiles.
    KernelSpec forwarder = MakeMinimalGen1DMKernel("forwarder");
    forwarder.source = KernelSpec::SourceCode{kForwarderSource};
    forwarder.advanced_options.mesh_socket_bindings = {
        MeshSocketBinding{.mesh_socket_parameter_name = MeshSocketParamName{"in"}, .accessor_name = "in"},
        MeshSocketBinding{.mesh_socket_parameter_name = MeshSocketParamName{"out"}, .accessor_name = "out"}};
    ProgramSpec spec{.name = "mesh_socket_smoke", .kernels = {forwarder}};
    spec.advanced_options.mesh_socket_parameters = {
        MeshSocketParameter{.unique_id = MeshSocketParamName{"in"}},
        MeshSocketParameter{.unique_id = MeshSocketParamName{"out"}}};
    spec.work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"forwarder"})};
    Program program(*mesh_device_, spec);
    EXPECT_NO_THROW(program.impl().compile(&mesh_device_->impl()));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
