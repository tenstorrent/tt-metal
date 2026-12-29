// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Invariants of ProgramAdvancedOptions::host_device_socket_parameters and
// KernelAdvancedOptions::host_device_socket_bindings: references, accessor names, kernel type, architecture,
// one binding kernel on one node of one device, and every parameter being bound.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <memory>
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

HostDeviceSocketParameter MakeD2HParameterForTest(const std::string& name) {
    return HostDeviceSocketParameter{
        .unique_id = HostDeviceSocketParamName{name}, .type = HostDeviceSocketParameter::D2H{}};
}

HostDeviceSocketBinding MakeBindingForTest(const std::string& parameter, const std::string& accessor) {
    return HostDeviceSocketBinding{
        .host_device_socket_parameter_name = HostDeviceSocketParamName{parameter}, .accessor_name = accessor};
}

// Not a public API: the minimal Gen1 spec (a DM and a compute kernel on node (0, 0)) plus a second DM kernel
// "dm_kernel_1" on node (1, 0).
ProgramSpec MakeGen1SpecWithDMKernelsOnTwoNodesForTest() {
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.kernels.push_back(MakeMinimalGen1DMKernel("dm_kernel_1", DataMovementProcessor::RISCV_1));
    spec.work_units.push_back(MakeMinimalWorkUnit("work_unit_1", NodeCoord{1, 0}, {"dm_kernel_1"}));
    return spec;
}

TEST_F(ProgramSpecTestGen1, CPU_HostDeviceSocketBindingIsAccepted) {
    // A data-movement kernel that binds a declared HostDeviceSocketParameter builds a Program.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.host_device_socket_parameters = {MakeD2HParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.host_device_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(ProgramSpecTestGen1, CPU_HostDeviceSocketBoundOnTwoNodesFails) {
    // Kernels on two nodes cannot bind the same host-device socket, because it has one endpoint core.
    ProgramSpec spec = MakeGen1SpecWithDMKernelsOnTwoNodesForTest();
    spec.advanced_options.host_device_socket_parameters = {MakeD2HParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.host_device_socket_bindings = {MakeBindingForTest("out", "out")};
    spec.kernels.back().advanced_options.host_device_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("HostDeviceSocketParameter 'out' is bound on 2 nodes")));
}

TEST(HostDeviceSocketBindingTwoDevices, CPU_HostDeviceSocketInProgramOnTwoDevicesFails) {
    // A Program that runs on two devices cannot use a host-device socket, because the socket is on one device.
    MetalEnv env(MetalEnvDescriptor{
        .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 2)});
    std::shared_ptr<distributed::MeshDevice> mesh_device =
        distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig(distributed::MeshShape{1, 2}));
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.host_device_socket_parameters = {MakeD2HParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.host_device_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("HostDeviceSocketParameter 'out' is in a Program that runs on 2 devices")));
}

TEST_F(ProgramSpecTestGen1, CPU_HostDeviceSocketBoundTwiceByOneKernelFails) {
    // One kernel cannot bind the same socket through two accessors.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.host_device_socket_parameters = {MakeD2HParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.host_device_socket_bindings = {
        MakeBindingForTest("out", "a"), MakeBindingForTest("out", "b")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("binds HostDeviceSocketParameter 'out' more than once")));
}

TEST_F(ProgramSpecTestGen1, CPU_HostDeviceSocketBindingToUnknownParameterFails) {
    // A binding must name a HostDeviceSocketParameter of the ProgramSpec.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.kernels[kDmKernel].advanced_options.host_device_socket_bindings = {MakeBindingForTest("missing", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("references unknown HostDeviceSocketParameter 'missing'")));
}

TEST_F(ProgramSpecTestGen1, CPU_UnboundHostDeviceSocketParameterFails) {
    // Every HostDeviceSocketParameter must be bound by a kernel.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.host_device_socket_parameters = {MakeD2HParameterForTest("unused")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("HostDeviceSocketParameter 'unused' is defined but not bound by any kernel")));
}

TEST_F(ProgramSpecTestGen1, CPU_DuplicateHostDeviceSocketParameterFails) {
    // Two HostDeviceSocketParameters cannot have the same name.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.host_device_socket_parameters = {
        MakeD2HParameterForTest("out"), MakeD2HParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.host_device_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("Duplicate HostDeviceSocketParameter name 'out'")));
}

TEST_F(ProgramSpecTestGen1, CPU_HostDeviceSocketBindingOnComputeKernelFails) {
    // Only data-movement kernels can bind a socket.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.host_device_socket_parameters = {MakeD2HParameterForTest("out")};
    spec.kernels[kComputeKernel].advanced_options.host_device_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("only data-movement kernels can bind a HostDeviceSocket")));
}

TEST_F(ProgramSpecTestGen1, CPU_DuplicateHostDeviceSocketAccessorNameFails) {
    // The accessor names of one kernel's socket bindings must be unique.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.advanced_options.host_device_socket_parameters = {
        MakeD2HParameterForTest("first"), MakeD2HParameterForTest("second")};
    spec.kernels[kDmKernel].advanced_options.host_device_socket_bindings = {
        MakeBindingForTest("first", "dup"), MakeBindingForTest("second", "dup")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("duplicate HostDeviceSocket accessor_name 'dup'")));
}

TEST_F(ProgramSpecTestQuasar, CPU_HostDeviceSocketBindingOnQuasarFails) {
    // A Quasar kernel cannot bind a host-device socket.
    ProgramSpec spec = MakeMinimalValidProgramSpec();
    spec.advanced_options.host_device_socket_parameters = {MakeD2HParameterForTest("out")};
    spec.kernels[kDmKernel].advanced_options.host_device_socket_bindings = {MakeBindingForTest("out", "out")};
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("host-device socket bindings are not supported on 2nd-gen architectures")));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
