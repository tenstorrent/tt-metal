// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT-compile tests for connecting a fabric mux client from a fabric mux binding token (mock 4-chip Wormhole). The
// kernels are compiled but never run.

#include <gtest/gtest.h>

#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "metal2_host_api/test_helpers/fabric_mock_fixture.hpp"

namespace tt::tt_metal {
namespace {

using test_helpers::MakeFabricMuxForTest;
using test_helpers::MakeSpecWithFabricMuxForTest;
using test_helpers::ProgramSpecFabric1DTest;

constexpr const char* kV1MuxClientKernel = R"(
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
void kernel_main() {
    auto mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux(fabric_mux::v1::mux);
    tt::tt_fabric::fabric_client_connect(mux);
    tt::tt_fabric::fabric_client_disconnect(mux);
    tt::tt_fabric::fabric_endpoint_terminate(fabric_mux::v1::mux);
}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxClientConnectsFromBindingJITSmoke) {
    // A V1 mux client connects, disconnects and ends from its binding token.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    spec.kernels[0].source = KernelSpec::SourceCode{kV1MuxClientKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

constexpr const char* kV1MuxClientWithBuffersKernel = R"(
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
void kernel_main() {
    constexpr auto token = fabric_mux::v1::mux;
    auto mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux<token.num_buffers_per_client()>(token);
    tt::tt_fabric::fabric_client_connect(mux);
    tt::tt_fabric::fabric_client_disconnect(mux);
    tt::tt_fabric::fabric_endpoint_terminate(token);
}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_V1MuxClientWithTokenBuffersConnectsFromBindingJITSmoke) {
    // A V1 mux client takes the buffers per client at compile time from its binding token.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(fixture_neighbour_direction());
    mux.num_buffers_per_client = 2;
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(mux);
    spec.kernels[0].source = KernelSpec::SourceCode{kV1MuxClientWithBuffersKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

constexpr const char* kV2MuxClientKernel = R"(
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
void kernel_main() {
    auto mux = tt::tt_fabric::FabricMuxV2Sender<>::build_from_binding(fabric_mux::v2::mux);
    mux.open();
    mux.close();
}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_V2MuxClientConnectsFromBindingJITSmoke) {
    // A V2 mux client opens and closes from its binding token.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{}));
    spec.kernels[0].source = KernelSpec::SourceCode{kV2MuxClientKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

constexpr const char* kV2MuxClientWithBuffersKernel = R"(
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
void kernel_main() {
    constexpr auto token = fabric_mux::v2::mux;
    auto mux = tt::tt_fabric::FabricMuxV2Sender<false, token.num_buffers_per_client()>::build_from_binding(token);
    mux.open();
    mux.close();
}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_V2MuxClientWithTokenBuffersConnectsFromBindingJITSmoke) {
    // A V2 mux client takes the buffers per client at compile time from its binding token.
    experimental::FabricMuxSpec mux =
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{});
    mux.num_buffers_per_client = 2;
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(mux);
    spec.kernels[0].source = KernelSpec::SourceCode{kV2MuxClientWithBuffersKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

constexpr const char* kMuxClientIfBoundKernel = R"(
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
void kernel_main() {
    if (const auto* token = fabric_mux::v2::get_token_if_present<"mux">()) {
        auto mux = tt::tt_fabric::FabricMuxV2Sender<>::build_from_binding(*token);
        mux.open();
        mux.close();
    }
}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_V2MuxClientConnectsFromTokenIfPresentJITSmoke) {
    // A V2 mux client connects from the token that get_token_if_present finds.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{}));
    spec.kernels[0].source = KernelSpec::SourceCode{kMuxClientIfBoundKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

constexpr const char* kKernelThatDoesNotUseTheMux = R"(
void kernel_main() {}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_KernelThatDoesNotUseItsV1MuxBindingJITSmoke) {
    // A kernel that binds a V1 mux compiles without any mux code of its own.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    spec.kernels[0].source = KernelSpec::SourceCode{kKernelThatDoesNotUseTheMux};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

TEST_F(ProgramSpecFabric1DTest, CPU_KernelThatDoesNotUseItsV2MuxBindingJITSmoke) {
    // A kernel that binds a V2 mux compiles without any mux code of its own.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{}));
    spec.kernels[0].source = KernelSpec::SourceCode{kKernelThatDoesNotUseTheMux};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

}  // namespace
}  // namespace tt::tt_metal
