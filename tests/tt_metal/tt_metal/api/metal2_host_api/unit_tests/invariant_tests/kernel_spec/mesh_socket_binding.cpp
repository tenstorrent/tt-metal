// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Invariants of ProgramAdvancedOptions::mesh_socket_parameters and KernelAdvancedOptions::mesh_socket_bindings:
// references, accessor names, kernel type and thread count, one binding kernel per node, and every parameter being
// bound.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <stdexcept>
#include <string>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalGen1ValidProgramSpec;
using test_helpers::MakeMinimalValidProgramSpec;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;
using test_helpers::ProgramSpecTestQuasar;

constexpr size_t kDmKernel = 0;
constexpr size_t kComputeKernel = 1;

MeshSocketParameter MakeParameterForTest(const std::string& name) {
    return MeshSocketParameter{.unique_id = MeshSocketParamName{name}};
}

MeshSocketBinding MakeBindingForTest(const std::string& parameter, const std::string& accessor) {
    return MeshSocketBinding{.mesh_socket_parameter_name = MeshSocketParamName{parameter}, .accessor_name = accessor};
}

// Not a public API: the minimal Gen1 spec (a DM and a compute kernel on node (0, 0)) plus a second DM kernel
// "dm_kernel_1" on `second_dm_node`.
ProgramSpec MakeGen1SpecWithSecondDMKernelForTest(const NodeCoord& second_dm_node) {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.kernels.push_back(MakeMinimalGen1DMKernel("dm_kernel_1", DataMovementProcessor::RISCV_1));
    if (second_dm_node == NodeCoord{0, 0}) {
        spec.work_units = {
            MakeMinimalWorkUnit("work_unit_0", NodeCoord{0, 0}, {"dm_kernel", "compute_kernel", "dm_kernel_1"})};
    } else {
        spec.work_units.push_back(MakeMinimalWorkUnit("work_unit_1", second_dm_node, {"dm_kernel_1"}));
    }
    return spec;
}

TEST_F(ProgramSpecTestGen1, CPU_MeshSocketBindingIsAccepted) {
    // A data-movement kernel that binds a declared MeshSocketParameter builds a Program.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(ProgramSpecTestGen1, CPU_MeshSocketBindingsOfTwoParametersInOneKernelAreAccepted) {
    // One kernel can bind two sockets, for example the receiver of one and the sender of another.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("in"), MakeParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {
        MakeBindingForTest("in", "in"), MakeBindingForTest("out", "out")};
    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(ProgramSpecTestGen1, CPU_MeshSocketBoundByTwoKernelsOnDifferentNodesIsAccepted) {
    // Kernels on different nodes can bind the same socket, one kernel on each endpoint core.
    ProgramSpec spec = MakeGen1SpecWithSecondDMKernelForTest(NodeCoord{1, 0});
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {MakeBindingForTest("out", "out")};
    spec.kernels.back().advanced_options.mesh_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(ProgramSpecTestGen1, CPU_MeshSocketBoundByTwoKernelsOnOneNodeFails) {
    // Two kernels on one node cannot bind the same socket.
    ProgramSpec spec = MakeGen1SpecWithSecondDMKernelForTest(NodeCoord{0, 0});
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {MakeBindingForTest("out", "out")};
    spec.kernels.back().advanced_options.mesh_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("MeshSocketParameter 'out' is bound by more than one kernel on a node")));
}

TEST_F(ProgramSpecTestGen1, CPU_MeshSocketBoundTwiceByOneKernelFails) {
    // One kernel cannot bind the same socket through two accessors.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {
        MakeBindingForTest("out", "a"), MakeBindingForTest("out", "b")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("binds MeshSocketParameter 'out' more than once")));
}

TEST_F(ProgramSpecTestGen1, CPU_MeshSocketBindingToUnknownParameterFails) {
    // A binding must name a MeshSocketParameter of the ProgramSpec.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {MakeBindingForTest("missing", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("references unknown MeshSocketParameter 'missing'")));
}

TEST_F(ProgramSpecTestGen1, CPU_UnboundMeshSocketParameterFails) {
    // Every MeshSocketParameter must be bound by a kernel.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("unused")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("MeshSocketParameter 'unused' is defined but not bound by any kernel")));
}

TEST_F(ProgramSpecTestGen1, CPU_DuplicateMeshSocketParameterFails) {
    // Two MeshSocketParameters cannot have the same name.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("out"), MakeParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("Duplicate MeshSocketParameter name 'out'")));
}

TEST_F(ProgramSpecTestGen1, CPU_MeshSocketBindingOnComputeKernelFails) {
    // Only data-movement kernels can bind a socket.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("out")};
    spec.kernels[kComputeKernel].advanced_options.mesh_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("only data-movement kernels can bind a MeshSocket")));
}

TEST_F(ProgramSpecTestGen1, CPU_DuplicateMeshSocketAccessorNameFails) {
    // The accessor names of one kernel's socket bindings must be unique.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("in"), MakeParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {
        MakeBindingForTest("in", "dup"), MakeBindingForTest("out", "dup")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("duplicate MeshSocket accessor_name 'dup'")));
}

TEST_F(ProgramSpecTestGen1, CPU_InvalidMeshSocketAccessorNameFails) {
    // An accessor name must be a valid C++ identifier, because it names the kernel's token.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {MakeBindingForTest("out", "1bad")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("must be a valid C++ identifier")));
}

TEST_F(ProgramSpecTestQuasar, CPU_MeshSocketBindingOnMultiThreadedKernelFails) {
    // A kernel with more than one thread cannot bind a socket, because its threads would share one socket.
    ProgramSpec spec = MakeMinimalValidProgramSpec();
    spec.kernels[kDmKernel].num_threads = 2;
    spec.advanced_options.mesh_socket_parameters = {MakeParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.mesh_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("only single-threaded kernels can bind a MeshSocket")));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
