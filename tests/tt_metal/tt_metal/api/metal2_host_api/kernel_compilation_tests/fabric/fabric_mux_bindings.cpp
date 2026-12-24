// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT-compile tests for fabric mux binding tokens: a kernel that binds a FabricMuxSpec gets a
// fabric_mux::v1::<accessor_name> or fabric_mux::v2::<accessor_name> token, after the version of the mux, which
// fabric_mux::v1::get_token_if_present or fabric_mux::v2::get_token_if_present also finds (mock 4-chip Wormhole).

#include <gtest/gtest.h>

#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "metal2_host_api/test_helpers/fabric_mock_fixture.hpp"

namespace tt::tt_metal {
namespace {

using test_helpers::MakeFabricMuxForTest;
using test_helpers::MakeSpecWithFabricMuxForTest;
using test_helpers::ProgramSpecFabric1DTest;

constexpr const char* kV1TokenKernel = R"(
#include <type_traits>
#include "api/dataflow/fabric_mux_binding_token.h"
static_assert(std::is_same_v<std::remove_cv_t<decltype(fabric_mux::v1::mux)>, FabricMuxV1BindingToken>);
static_assert(fabric_mux::v1::get_token_if_present<"mux">() == &fabric_mux::v1::mux, "fabric_mux::v1::mux is bound");
void kernel_main() {}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_V1FabricMuxBindingEmitsV1TokenJITSmoke) {
    // A kernel that binds a V1 mux gets a V1 token in fabric_mux::v1, which get_token_if_present finds.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(MakeFabricMuxForTest(fixture_neighbour_direction()));
    spec.kernels[0].source = KernelSpec::SourceCode{kV1TokenKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

constexpr const char* kV2TokenKernel = R"(
#include <type_traits>
#include "api/dataflow/fabric_mux_binding_token.h"
static_assert(std::is_same_v<std::remove_cv_t<decltype(fabric_mux::v2::mux)>, FabricMuxV2BindingToken>);
static_assert(fabric_mux::v2::get_token_if_present<"mux">() == &fabric_mux::v2::mux, "fabric_mux::v2::mux is bound");
static_assert(fabric_mux::v1::get_token_if_present<"mux">() == nullptr, "no V1 mux is bound");
void kernel_main() {}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_V2FabricMuxBindingEmitsV2TokenJITSmoke) {
    // A kernel that binds a V2 mux gets a V2 token in fabric_mux::v2, which get_token_if_present finds, and no V1
    // token.
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{}));
    spec.kernels[0].source = KernelSpec::SourceCode{kV2TokenKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

constexpr const char* kV1TokenBuffersKernel = R"(
#include "api/dataflow/fabric_mux_binding_token.h"
static_assert(fabric_mux::v1::mux.num_buffers_per_client() == 3, "the token gives the spec's buffers per client");
void kernel_main() {}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_V1FabricMuxTokenGivesBuffersPerClientAtCompileTimeJITSmoke) {
    // A V1 mux token gives the mux's num_buffers_per_client as a compile-time value.
    experimental::FabricMuxSpec mux = MakeFabricMuxForTest(fixture_neighbour_direction());
    mux.num_buffers_per_client = 3;
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(mux);
    spec.kernels[0].source = KernelSpec::SourceCode{kV1TokenBuffersKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

constexpr const char* kV2TokenBuffersKernel = R"(
#include "api/dataflow/fabric_mux_binding_token.h"
static_assert(fabric_mux::v2::mux.num_buffers_per_client() == 3, "the token gives the spec's buffers per client");
void kernel_main() {}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_V2FabricMuxTokenGivesBuffersPerClientAtCompileTimeJITSmoke) {
    // A V2 mux token gives the mux's num_buffers_per_client as a compile-time value.
    experimental::FabricMuxSpec mux =
        MakeFabricMuxForTest(fixture_neighbour_direction(), experimental::FabricMuxSpecV2Config{});
    mux.num_buffers_per_client = 3;
    ProgramSpec spec = MakeSpecWithFabricMuxForTest(mux);
    spec.kernels[0].source = KernelSpec::SourceCode{kV2TokenBuffersKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

constexpr const char* kNoMuxTokenKernel = R"(
#include "api/dataflow/fabric_mux_binding_token.h"
static_assert(fabric_mux::v1::get_token_if_present<"mux">() == nullptr, "no V1 mux is bound");
static_assert(fabric_mux::v2::get_token_if_present<"mux">() == nullptr, "no V2 mux is bound");
void kernel_main() {}
)";

TEST_F(ProgramSpecFabric1DTest, CPU_FabricMuxTokenIfPresentIsNullWithoutBindingJITSmoke) {
    // fabric_mux::v1 and fabric_mux::v2 get_token_if_present are nullptr in a kernel that binds no mux.
    ProgramSpec spec = test_helpers::MakeSpecWithFabricConnectionForTest(
        test_helpers::MakeFabricConnectionForTest(experimental::Fabric1DTargets{fixture_neighbour_direction()}));
    spec.kernels[0].source = KernelSpec::SourceCode{kNoMuxTokenKernel};
    EXPECT_NO_THROW(distributed::MeshWorkload(fixture_device(), spec));
}

}  // namespace
}  // namespace tt::tt_metal
