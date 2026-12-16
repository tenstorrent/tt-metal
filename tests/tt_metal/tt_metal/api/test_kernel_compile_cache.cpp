// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The same data-movement source on BRISC and NCRISC in one program must build two binaries, one per
// processor (the kernel cache must not dedupe them). Mock Blackhole, compile only.

#include <gtest/gtest.h>
#include <enchantum/enchantum.hpp>
#include <cstdint>
#include <filesystem>
#include <string>

#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build.hpp"
#include "jit_build/build_env_manager.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal {

// Named namespace (not anonymous): gtest's generated test classes derive from the fixture with external linkage.
class KernelCompileCacheTest : public test_helpers::MockMeshDeviceFixture<tt::ARCH::BLACKHOLE> {};

TEST_F(KernelCompileCacheTest, EquivalentDataMovementKernelsWithDifferentProcessors) {
    const std::filesystem::path kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";
    jit_build_cache_clear();

    auto make_dm_kernel = [&](const char* name, DataMovementProcessor processor, NOC noc) {
        return KernelSpec{
            .unique_id = KernelSpecName{name},
            .source = kernel_file,
            .hw_config = DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{.processor = processor, .noc = noc}},
        };
    };
    ProgramSpec spec{
        .name = "kernel_compile_cache",
        .kernels =
            {make_dm_kernel("riscv_0", DataMovementProcessor::RISCV_0, NOC::NOC_0),
             make_dm_kernel("riscv_1", DataMovementProcessor::RISCV_1, NOC::NOC_1)},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {KernelSpecName{"riscv_0"}, KernelSpecName{"riscv_1"}},
            .target_nodes = CoreCoord{0, 0}}},
    };
    Program program(*mesh_device_, spec);
    program.impl().compile(&mesh_device_->impl());

    for (const char* name : {"riscv_0", "riscv_1"}) {
        const auto kernel = program.impl().get_kernel_by_spec_name(name);
        auto& context = MetalContext::instance(kernel->get_context_id());
        const uint32_t core_idx =
            context.hal().get_programmable_core_type_index(kernel->get_kernel_programmable_core_type());
        const uint32_t class_idx = enchantum::to_underlying(kernel->get_kernel_processor_class());
        const JitBuildState& build_state = context.build_env_manager().get_kernel_build_state(
            mesh_device_->build_id(), core_idx, class_idx, kernel->get_kernel_processor_type(0));
        const std::string elf_file_path = build_state.get_target_out_path(kernel->get_full_kernel_name());
        EXPECT_TRUE(std::filesystem::exists(elf_file_path)) << name << ": " << elf_file_path;
    }
}

}  // namespace tt::tt_metal
