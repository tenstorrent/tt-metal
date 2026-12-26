// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT-compile tests for KernelAdvancedOptions::llk_debug_mode: a kernel is compiled in LLK debug mode (LLK asserts
// on) as its mode and the LLK asserts runtime option (TT_METAL_LLK_ASSERTS) say (mock Wormhole).

#include <gtest/gtest.h>
#include <memory>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/context/metal_env_accessor.hpp"
#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"

namespace tt::tt_metal::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using test_helpers::MakeMinimalGen1ComputeKernel;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;

// Fails to compile unless the kernel is compiled in LLK debug mode. With the Watcher and lightweight asserts off,
// LLK asserts are standalone (ENABLE_LLK_ASSERT_ONLY).
constexpr const char* kRequiresLlkDebugSource = R"(
#ifndef ENABLE_LLK_ASSERT
#error "kernel is not compiled in LLK debug mode"
#endif
#ifndef ENABLE_LLK_ASSERT_ONLY
#error "LLK asserts are not standalone"
#endif
void kernel_main() {}
)";

// Fails to compile when the kernel is compiled in LLK debug mode.
constexpr const char* kForbidsLlkDebugSource = R"(
#ifdef ENABLE_LLK_ASSERT
#error "kernel is compiled in LLK debug mode"
#endif
void kernel_main() {}
)";

// Each test opens its own mock Wormhole MetalEnv, so the runtime options it sets do not leak into other tests.
class LlkDebugModeCompileTest : public ::testing::Test {
protected:
    // Opens a 1x1 mock Wormhole MeshDevice with the LLK asserts runtime option set to `llk_asserts`.
    std::shared_ptr<distributed::MeshDevice> OpenMockMeshDeviceWithLlkAsserts(bool llk_asserts) {
        env_ = std::make_unique<MetalEnv>(MetalEnvDescriptor{
            .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
        MetalEnvAccessor(*env_).impl().get_rtoptions().set_llk_asserts(llk_asserts);
        mesh_device_ = distributed::MeshDevice::open_mesh_device(
            *env_, distributed::MeshDeviceConfig(distributed::MeshShape{1, 1}));
        return mesh_device_;
    }

    void TearDown() override {
        mesh_device_.reset();
        env_.reset();
    }

private:
    std::unique_ptr<MetalEnv> env_;  // outlives the mesh
    std::shared_ptr<distributed::MeshDevice> mesh_device_;
};

// Test helper (not a public API): a ProgramSpec that runs `kernel` alone on node (0, 0).
ProgramSpec MakeOneKernelProgramSpec(const KernelSpec& kernel) {
    return ProgramSpec{
        .name = "llk_debug_mode",
        .kernels = {kernel},
        .work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {kernel.unique_id.get()})},
    };
}

// Test helper (not a public API): JIT-compiles every kernel of `program` for the first device of `mesh_device`.
void CompileProgram(distributed::MeshDevice& mesh_device, Program& program) {
    program.impl().compile(mesh_device.impl().get_devices()[0]);
}

TEST_F(LlkDebugModeCompileTest, CPU_EnabledKernelIsCompiledInLlkDebugModeWithLlkAssertsOff) {
    // ENABLE compiles the kernel in LLK debug mode, also when the LLK asserts runtime option is off.
    std::shared_ptr<distributed::MeshDevice> mesh_device = OpenMockMeshDeviceWithLlkAsserts(false);
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{kRequiresLlkDebugSource};
    kernel.advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    Program program(*mesh_device, MakeOneKernelProgramSpec(kernel));

    EXPECT_NO_THROW(CompileProgram(*mesh_device, program));
}

TEST_F(LlkDebugModeCompileTest, CPU_EnabledComputeKernelIsCompiledInLlkDebugModeWithLlkAssertsOff) {
    // ENABLE compiles a compute kernel in LLK debug mode, also when the LLK asserts runtime option is off.
    std::shared_ptr<distributed::MeshDevice> mesh_device = OpenMockMeshDeviceWithLlkAsserts(false);
    KernelSpec kernel = MakeMinimalGen1ComputeKernel("compute");
    kernel.source = KernelSpec::SourceCode{kRequiresLlkDebugSource};
    kernel.advanced_options.llk_debug_mode = LLKDebugMode::ENABLE;
    Program program(*mesh_device, MakeOneKernelProgramSpec(kernel));

    EXPECT_NO_THROW(CompileProgram(*mesh_device, program));
}

TEST_F(LlkDebugModeCompileTest, CPU_DisabledKernelIsNotCompiledInLlkDebugModeWithLlkAssertsOn) {
    // DISABLE keeps the kernel out of LLK debug mode, also when the LLK asserts runtime option is on.
    std::shared_ptr<distributed::MeshDevice> mesh_device = OpenMockMeshDeviceWithLlkAsserts(true);
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{kForbidsLlkDebugSource};
    kernel.advanced_options.llk_debug_mode = LLKDebugMode::DISABLE;
    Program program(*mesh_device, MakeOneKernelProgramSpec(kernel));

    EXPECT_NO_THROW(CompileProgram(*mesh_device, program));
}

TEST_F(LlkDebugModeCompileTest, CPU_DefaultKernelIsCompiledInLlkDebugModeWithLlkAssertsOn) {
    // DEFAULT follows the LLK asserts runtime option: on.
    std::shared_ptr<distributed::MeshDevice> mesh_device = OpenMockMeshDeviceWithLlkAsserts(true);
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{kRequiresLlkDebugSource};
    kernel.advanced_options.llk_debug_mode = LLKDebugMode::DEFAULT;
    Program program(*mesh_device, MakeOneKernelProgramSpec(kernel));

    EXPECT_NO_THROW(CompileProgram(*mesh_device, program));
}

TEST_F(LlkDebugModeCompileTest, CPU_DefaultKernelIsNotCompiledInLlkDebugModeWithLlkAssertsOff) {
    // DEFAULT follows the LLK asserts runtime option: off.
    std::shared_ptr<distributed::MeshDevice> mesh_device = OpenMockMeshDeviceWithLlkAsserts(false);
    KernelSpec kernel = MakeMinimalGen1DMKernel("dm");
    kernel.source = KernelSpec::SourceCode{kForbidsLlkDebugSource};
    kernel.advanced_options.llk_debug_mode = LLKDebugMode::DEFAULT;
    Program program(*mesh_device, MakeOneKernelProgramSpec(kernel));

    EXPECT_NO_THROW(CompileProgram(*mesh_device, program));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal::experimental
