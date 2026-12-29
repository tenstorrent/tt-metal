// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DFB TRISC role mask that a kernel's binding handle and kernel_bindings_generated.h carry to device code.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <memory>
#include <optional>
#include <string>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build_env_manager.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"
#include "tt_metal/hw/inc/internal/tt-2xx/dataflow_buffer/dataflow_buffer_config.h"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalGen1ValidProgramSpec;
using test_helpers::MakeMinimalValidProgramSpec;
using test_helpers::ProgramSpecTestGen1;
using test_helpers::ProgramSpecTestQuasar;

// The trisc_roles on the kernel's binding handle for this accessor; nullopt if the kernel does not bind it.
std::optional<uint8_t> BindingTriscRoles(const Kernel& kernel, const std::string& accessor) {
    std::optional<uint8_t> roles;
    kernel.process_dataflow_buffer_binding_handles([&](const std::string& name,
                                                       uint16_t /*logical_dfb_id*/,
                                                       bool /*is_relay*/,
                                                       uint8_t /*prefetcher_pipe_id*/,
                                                       const std::optional<LLKMetadata>& /*metadata*/,
                                                       uint8_t /*pap*/,
                                                       uint8_t /*cap*/,
                                                       uint8_t trisc_roles) {
        if (name == accessor) {
            roles = trisc_roles;
        }
    });
    return roles;
}

// The kernel_bindings_generated.h the JIT wrote for this kernel.
std::string GeneratedBindingsHeader(distributed::MeshDevice& mesh_device, const Kernel& kernel) {
    const auto& build_env =
        mesh_device.impl().metal_context().build_env_manager().get_device_build_env(mesh_device.build_id()).build_env;
    std::ifstream file(
        build_env.get_out_kernel_root_path() + kernel.get_full_kernel_name() + "/kernel_bindings_generated.h");
    EXPECT_TRUE(file.is_open());
    std::stringstream content;
    content << file.rdbuf();
    return content.str();
}

void ExpectComputeConsumerRoles(distributed::MeshDevice& mesh_device, const ProgramSpec& spec, uint8_t expected) {
    distributed::MeshWorkload workload(mesh_device, spec);
    Program& program = workload.get_programs().begin()->second;
    program.impl().finalize_dataflow_buffer_configs();
    const auto dfb = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("dfb_0"));
    ASSERT_NE(dfb, nullptr);
    EXPECT_EQ(dfb->tensix_trisc_mask, expected);

    const std::shared_ptr<Kernel> compute = program.impl().get_kernel_by_spec_name("compute_kernel");
    EXPECT_EQ(BindingTriscRoles(*compute, "input_dfb"), std::optional<uint8_t>{expected});

    // The table must precede the DataflowBuffer code, which is parsed when the header includes it.
    const std::string header = GeneratedBindingsHeader(mesh_device, *compute);
    const size_t define_pos = header.find("#define KERNEL_DFB_TRISC_ROLES");
    const size_t table_pos = header.find(fmt::format("kernel_trisc_roles[1] = {{0x{:x}u}}", expected));
    const size_t include_pos = header.find("#include \"api/dataflow/dataflow_buffer.h\"");
    ASSERT_NE(define_pos, std::string::npos) << header;
    ASSERT_NE(table_pos, std::string::npos) << header;
    ASSERT_NE(include_pos, std::string::npos) << header;
    EXPECT_LT(define_pos, include_pos);
    EXPECT_LT(table_pos, include_pos);
}

TEST_F(ProgramSpecTestQuasar, CPU_DFBTriscRolesConsumerT0) {
    ExpectComputeConsumerRoles(*mesh_device_, MakeMinimalValidProgramSpec(), DFB_TRISC_ROLE_CONSUMER_T0);
}

TEST_F(ProgramSpecTestQuasar, CPU_DFBTriscRolesConsumerT3) {
    ProgramSpec spec = MakeMinimalValidProgramSpec();
    auto& compute_cfg = std::get<ComputeHardwareConfig>(spec.kernels[1].hw_config);
    compute_cfg.config_2xx = ComputeHardwareConfig::Compute2XXConfig{};
    compute_cfg.config_2xx->sfpu_pipeline_consumed_dfbs.push_back(DFBSpecName{"dfb_0"});
    ExpectComputeConsumerRoles(*mesh_device_, spec, DFB_TRISC_ROLE_CONSUMER_T3);
}

TEST_F(ProgramSpecTestGen1, CPU_DFBTriscRolesNotEmittedGen1) {
    distributed::MeshWorkload workload(*mesh_device_, MakeMinimalGen1ValidProgramSpec());
    const Program& program = workload.get_programs().begin()->second;
    for (const std::string kernel_name : {"dm_kernel", "compute_kernel"}) {
        SCOPED_TRACE(kernel_name);
        const std::shared_ptr<Kernel> kernel = program.impl().get_kernel_by_spec_name(kernel_name);
        EXPECT_THAT(
            GeneratedBindingsHeader(*mesh_device_, *kernel),
            ::testing::Not(::testing::HasSubstr("KERNEL_DFB_TRISC_ROLES")));
    }
}

}  // namespace
}  // namespace tt::tt_metal::experimental
