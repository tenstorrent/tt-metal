// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <enchantum/enchantum.hpp>
#include <cstdint>
#include <filesystem>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include "jit_build/build.hpp"
#include "jit_build/build_env_manager.hpp"
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <set>
#include <vector>
#include "impl/kernels/kernel.hpp"
// Access to internal API: ProgramImpl::get_kernels, MeshDeviceImpl
#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"

using namespace tt::tt_metal;

// Two data-movement kernels built from the same source, each on its own data-movement processor, must each get
// their own ELF.
TEST_F(MeshDeviceFixture, TensixTestEquivalentDataMovementKernelsWithDifferentProcessors) {
    const std::string kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy_named_args.cpp";

    for (const auto& mesh_device : this->devices_) {
        jit_build_cache_clear();

        // On Wormhole and Blackhole the two kernels are pinned to RISCV_0 and RISCV_1. Quasar ignores config_1xx
        // and assigns each kernel a data-movement processor of its own.
        const std::vector<DataMovementProcessor> processors = {
            DataMovementProcessor::RISCV_0, DataMovementProcessor::RISCV_1};
        std::vector<KernelSpec> kernel_specs;
        std::vector<KernelSpecName> kernel_names;
        for (size_t i = 0; i < processors.size(); i++) {
            const KernelSpecName name{"dram_copy_" + std::to_string(i)};
            kernel_names.push_back(name);
            kernel_specs.push_back(KernelSpec{
                .unique_id = name,
                .source = std::filesystem::path(kernel_file),
                .num_threads = 1,
                .runtime_arg_schema =
                    {.runtime_arg_names =
                         {"l1_buffer_addr",
                          "dram_buffer_src_addr",
                          "dram_src_bank_id",
                          "dram_buffer_dst_addr",
                          "dram_dst_bank_id",
                          "dram_buffer_size"}},
                .hw_config =
                    DataMovementHardwareConfig{
                        .config_1xx =
                            DataMovementHardwareConfig::DataMovement1XXConfig{
                                // Both kernels on the same NOC, so that they differ in their processor only (as
                                // the two Gen 1 kernels of this test did). Sharing a dedicated NOC has to be
                                // requested; the program is only compiled, so the traffic rule does not matter.
                                .processor = processors[i],
                                .noc = NOC::RISCV_0_default,
                                .dedicated_noc_sharing = DedicatedNocSharing::SHARED_DISJOINT_TRAFFIC,
                            },
                    },
            });
        }
        ProgramSpec spec{
            .name = "equivalent_dm_kernels",
            .kernels = kernel_specs,
            .work_units = {WorkUnitSpec{
                .name = "main", .kernels = kernel_names, .target_nodes = NodeCoord{0, 0}}},
        };
        Program program = Program(*mesh_device, spec);
        program.impl().compile(mesh_device.get());

        const uint32_t tensix_core_type =
            MetalContext::instance().hal().get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
        const uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);

        std::set<int> processor_ids;
        for (const auto& kernel_name : kernel_names) {
            const auto kernel = program.impl().get_kernel_by_spec_name(kernel_name.get());
            ASSERT_EQ(kernel->get_kernel_processor_class(), HalProcessorClassType::DM);
            const int processor_id = kernel->get_kernel_processor_type(0);
            processor_ids.insert(processor_id);
            const JitBuildState& build_state =
                mesh_device->impl().metal_context().build_env_manager().get_kernel_build_state(
                    mesh_device->build_id(), tensix_core_type, dm_class_idx, processor_id);
            const std::string elf_file_path = build_state.get_target_out_path(kernel->get_full_kernel_name());
            EXPECT_TRUE(std::filesystem::exists(elf_file_path))
                << "No ELF for kernel " << kernel_name.get() << " on data-movement processor " << processor_id << ": "
                << elf_file_path;
        }
        EXPECT_EQ(processor_ids.size(), kernel_names.size()) << "The two kernels must be on different processors";
    }
}
