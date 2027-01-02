// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// KernelAdvancedOptions fields that must (or must not) change the kernel's JIT cache key (compute_hash).

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {

using distributed::H2DMode;
using test_helpers::BindTensorParameterToKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalGen1ValidProgramSpec;
using test_helpers::MakeMinimalTensorParameter;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;

TEST_F(ProgramSpecTestGen1, CPU_TensorBindingSequenceMemberPartitionAffectsKernelHash) {
    // Same bindings {a, ab, bc, c}; sequences differ only by member partition {"a","bc"} vs {"ab","c"}.
    // Without per-member length delimiting those would hash identically.
    auto make_spec = [](std::vector<std::string> members) {
        ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
        spec.tensor_parameters = {
            MakeMinimalTensorParameter("t_a"),
            MakeMinimalTensorParameter("t_ab"),
            MakeMinimalTensorParameter("t_bc"),
            MakeMinimalTensorParameter("t_c"),
        };
        BindTensorParameterToKernel(spec.kernels[0], "t_a", "a");
        BindTensorParameterToKernel(spec.kernels[0], "t_ab", "ab");
        BindTensorParameterToKernel(spec.kernels[0], "t_bc", "bc");
        BindTensorParameterToKernel(spec.kernels[0], "t_c", "c");
        spec.kernels[0].advanced_options.tensor_binding_sequences = {
            KernelAdvancedOptions::TensorBindingSequence{.sequence_name = "inputs", .members = std::move(members)},
        };
        return spec;
    };

    Program prog_left(*mesh_device_, make_spec({"a", "bc"}));
    Program prog_right(*mesh_device_, make_spec({"ab", "c"}));

    auto hash_left = prog_left.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash();
    auto hash_right = prog_right.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash();
    EXPECT_NE(hash_left, hash_right)
        << "Tensor binding sequences with different member partitions must not share a JIT cache slot.";
}

TEST_F(ProgramSpecTestGen1, CPU_SocketTypeOfABindingAffectsKernelHash) {
    // A kernel that binds a MeshSocket and one that binds a host-device socket must not share a JIT cache slot.
    ProgramSpec mesh_spec = MakeMinimalGen1ValidProgramSpec();
    mesh_spec.advanced_options.mesh_socket_parameters = {{.unique_id = MeshSocketParamName{"socket"}}};
    mesh_spec.kernels[0].advanced_options.mesh_socket_bindings = {
        {.mesh_socket_parameter_name = MeshSocketParamName{"socket"}, .accessor_name = "socket"}};
    ProgramSpec host_spec = MakeMinimalGen1ValidProgramSpec();
    host_spec.advanced_options.host_device_socket_parameters = {
        {.unique_id = HostDeviceSocketParamName{"socket"}, .type = HostDeviceSocketParameter::D2H{}}};
    host_spec.kernels[0].advanced_options.host_device_socket_bindings = {
        {.host_device_socket_parameter_name = HostDeviceSocketParamName{"socket"}, .accessor_name = "socket"}};
    Program with_mesh_socket(*mesh_device_, mesh_spec);
    Program with_host_device_socket(*mesh_device_, host_spec);
    EXPECT_NE(
        with_mesh_socket.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash(),
        with_host_device_socket.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash());
}

TEST_F(ProgramSpecTestGen1, CPU_DirectionOfAHostDeviceSocketAffectsKernelHash) {
    // An H2DSocket binding and a D2HSocket binding with the same names give the kernel different tokens, so the two
    // kernels must not share a JIT cache slot.
    ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    spec.kernels[0].advanced_options.host_device_socket_bindings = {
        {.host_device_socket_parameter_name = HostDeviceSocketParamName{"socket"}, .accessor_name = "socket"}};
    spec.advanced_options.host_device_socket_parameters = {
        {.unique_id = HostDeviceSocketParamName{"socket"}, .type = HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH}}};
    Program with_h2d_socket(*mesh_device_, spec);
    spec.advanced_options.host_device_socket_parameters[0].type = HostDeviceSocketParameter::D2H{};
    Program with_d2h_socket(*mesh_device_, spec);
    EXPECT_NE(
        with_h2d_socket.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash(),
        with_d2h_socket.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash());
}

TEST_F(ProgramSpecTestGen1, CPU_DifferentCompileTimeVarargsProducesDifferentKernelHash) {
    auto make_program = [this](std::vector<uint32_t> varargs) {
        NodeCoord node{0, 0};
        auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
        dm_kernel.advanced_options.compile_time_varargs = std::move(varargs);
        ProgramSpec spec;
        spec.name = "cta_varargs_hash";
        spec.kernels = {dm_kernel};
        spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", node, {"dm_kernel"})};
        return Program(*mesh_device_, spec);
    };

    Program prog_a = make_program({0x11112222u, 0x33334444u});
    Program prog_b = make_program({0xAAAABBBBu, 0xCCCCDDDDu});
    EXPECT_NE(
        prog_a.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash(),
        prog_b.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash());
}

TEST_F(ProgramSpecTestGen1, CPU_IdenticalCompileTimeVarargsProducesIdenticalKernelHash) {
    auto make_program = [this] {
        NodeCoord node{0, 0};
        auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
        dm_kernel.advanced_options.compile_time_varargs = {0xCAFEBABEu, 0xDEADBEEFu};
        ProgramSpec spec;
        spec.name = "cta_varargs_hash_ident";
        spec.kernels = {dm_kernel};
        spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", node, {"dm_kernel"})};
        return Program(*mesh_device_, spec);
    };

    Program prog_a = make_program();
    Program prog_b = make_program();
    EXPECT_EQ(
        prog_a.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash(),
        prog_b.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash());
}

// Prefix length is part of the cache key even when positional CTA words are unchanged.
TEST_F(ProgramSpecTestGen1, CPU_DifferentCompileTimeVarargCountProducesDifferentKernelHash) {
    NodeCoord node{0, 0};
    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.advanced_options.compile_time_varargs = {0xCAFEBABEu, 0xDEADBEEFu};
    ProgramSpec spec;
    spec.name = "cta_varargs_hash_count";
    spec.kernels = {dm_kernel};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", node, {"dm_kernel"})};

    Program prog_a(*mesh_device_, spec);
    Program prog_b(*mesh_device_, spec);
    auto kernel_a = prog_a.impl().get_kernel_by_spec_name("dm_kernel");
    auto kernel_b = prog_b.impl().get_kernel_by_spec_name("dm_kernel");
    ASSERT_EQ(kernel_a->get_compile_time_vararg_count(), 2u);
    ASSERT_EQ(kernel_b->get_compile_time_vararg_count(), 2u);
    ASSERT_EQ(kernel_a->compute_hash(), kernel_b->compute_hash());

    kernel_b->set_compile_time_vararg_count(1u);
    EXPECT_NE(kernel_a->compute_hash(), kernel_b->compute_hash());
}

TEST_F(ProgramSpecTestGen1, CPU_LlkDebugModeEnableAndDisableProduceDifferentKernelHashes) {
    // A kernel compiled in LLK debug mode and the same kernel compiled out of it do not share a JIT cache slot.
    auto make_spec = [](LLKDebugMode mode) {
        ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
        spec.kernels[0].advanced_options.llk_debug_mode = mode;
        return spec;
    };
    Program enabled(*mesh_device_, make_spec(LLKDebugMode::ENABLE));
    Program disabled(*mesh_device_, make_spec(LLKDebugMode::DISABLE));

    EXPECT_NE(
        enabled.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash(),
        disabled.impl().get_kernel_by_spec_name("dm_kernel")->compute_hash());
}

}  // namespace
}  // namespace tt::tt_metal::experimental
