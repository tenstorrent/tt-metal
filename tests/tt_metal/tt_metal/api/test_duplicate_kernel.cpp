// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "llrt/core_descriptor.hpp"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <exception>
#include <map>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "compile_program_with_kernel_path_env_var_fixture.hpp"
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include "mesh_dispatch_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include "gtest/gtest.h"
#include <tt-metalium/workload/program.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include <memory>

namespace tt::tt_metal {

using namespace tt;

namespace test_duplicate_kernel_ns {

// Kernels that take no arguments. The tests only build programs; they do not compile or run the kernels.
const char* const kBlankDmKernelPath = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";
const char* const kBlankComputeKernelPath = "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp";

// A data-movement kernel on DataMovementProcessor::RISCV_0 (the processor is ignored on Quasar).
KernelSpec make_dm_kernel(const std::string& name) {
    return KernelSpec{
        .unique_id = KernelSpecName{name},
        .source = kBlankDmKernelPath,
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_0,
                        .noc = tt_metal::NOC::RISCV_0_default,
                    },
            },
    };
}

KernelSpec make_compute_kernel(const std::string& name) {
    return KernelSpec{
        .unique_id = KernelSpecName{name},
        .source = kBlankComputeKernelPath,
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi4,
                .enable_32_bit_dest = false,
            },
    };
}

// A ProgramSpec with all of `kernels` in one work unit on `nodes`.
ProgramSpec make_spec(
    const std::vector<KernelSpec>& kernels, const Nodes& nodes) {
    std::vector<KernelSpecName> kernel_names;
    kernel_names.reserve(kernels.size());
    for (const auto& kernel : kernels) {
        kernel_names.push_back(kernel.unique_id);
    }
    return ProgramSpec{
        .name = "duplicate_kernel",
        .kernels = kernels,
        .work_units = {WorkUnitSpec{.name = "main", .kernels = kernel_names, .target_nodes = nodes}},
    };
}

CoreRange all_compute_cores(const std::shared_ptr<distributed::MeshDevice>& device) {
    CoreCoord compute_grid = device->compute_with_storage_grid_size();
    return CoreRange(CoreCoord(0, 0), CoreCoord(compute_grid.x - 1, compute_grid.y - 1));
}

}  // namespace test_duplicate_kernel_ns

// Ensures we cannot create duplicate kernels
TEST_F(MeshDispatchFixture, TensixFailOnDuplicateKernelCreationDataflow) {
    for (const auto& device : this->devices_) {
        // Wormhole and Blackhole: two data-movement kernels that both claim DataMovementProcessor::RISCV_0.
        // Quasar does not pin a kernel to a data-movement processor, so there a core is over-subscribed by giving it
        // one more single-threaded data-movement kernel than it has data-movement processors.
        size_t num_kernels = 2;
        if (device->arch() == tt::ARCH::QUASAR) {
            num_kernels = MetalContext::instance().hal().get_processor_types_count(
                              HalProgrammableCoreType::TENSIX, ttsl::as_underlying_type(HalProcessorClassType::DM)) +
                          1;
        }
        std::vector<KernelSpec> kernels;
        kernels.reserve(num_kernels);
        for (size_t i = 0; i < num_kernels; i++) {
            kernels.push_back(test_duplicate_kernel_ns::make_dm_kernel("dm_" + std::to_string(i)));
        }
        EXPECT_THROW(
            {
                Program(
                    *device,
                    test_duplicate_kernel_ns::make_spec(kernels, test_duplicate_kernel_ns::all_compute_cores(device)));
            },
            std::exception);
    }
}

TEST_F(MeshDispatchFixture, TensixFailOnDuplicateKernelCreationCompute) {
    for (const auto& device : this->devices_) {
        EXPECT_THROW(
            {
                Program(
                    *device,
                    test_duplicate_kernel_ns::make_spec(
                        {test_duplicate_kernel_ns::make_compute_kernel("compute_0"),
                         test_duplicate_kernel_ns::make_compute_kernel("compute_1")},
                        test_duplicate_kernel_ns::all_compute_cores(device)));
            },
            std::exception);
    }
}

TEST_F(MeshDispatchFixture, TensixPassOnNormalKernelCreation) {
    for ([[maybe_unused]] const auto& mesh_device : this->devices_) {
        const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
        if (grid.x < 2) {
            GTEST_SKIP() << "Needs a compute grid at least 2 cores wide (the test uses cores (0, 0) and (1, 0)); "
                         << "this device has " << grid.x << "x" << grid.y << ".";
        }
        // Two compute kernels, each on its own core.
        const auto compute_0 = test_duplicate_kernel_ns::make_compute_kernel("compute_0");
        const auto compute_1 = test_duplicate_kernel_ns::make_compute_kernel("compute_1");
        ProgramSpec spec{
            .name = "normal_kernel_creation",
            .kernels = {compute_0, compute_1},
            .work_units =
                {WorkUnitSpec{
                     .name = "work_unit_0", .kernels = {compute_0.unique_id}, .target_nodes = CoreCoord(1, 0)},
                 WorkUnitSpec{
                     .name = "work_unit_1", .kernels = {compute_1.unique_id}, .target_nodes = CoreCoord(0, 0)}},
        };
        EXPECT_NO_THROW({ Program(*mesh_device, spec); });
    }
}

TEST_F(MeshDispatchFixture, TensixPassOnMixedOverlapKernelCreation) {
    for (const auto& device : this->devices_) {
        // A data-movement kernel and a compute kernel on the same cores.
        EXPECT_NO_THROW({
            Program(
                *device,
                test_duplicate_kernel_ns::make_spec(
                    {test_duplicate_kernel_ns::make_dm_kernel("dm"),
                     test_duplicate_kernel_ns::make_compute_kernel("compute")},
                    test_duplicate_kernel_ns::all_compute_cores(device)));
        });
    }
}

// A data movement processor runs one kernel per core: a kernel that would share a processor with an earlier kernel on
// any of its cores is refused, and the other processor of each core stays free.
TEST(DataMovementKernelPlacement, CPU_EachProcessorRunsOneKernelPerCore) {
    MetalEnv env{{.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)}};
    auto device =
        distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
    const CoreCoord core0{0, 0};
    const CoreCoord core1{1, 0};
    auto create_error = [](Program& program, const CoreRange& cores, DataMovementProcessor processor, NOC noc) {
        try {
            CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy.cpp",
                cores,
                DataMovementConfig{.processor = processor, .noc = noc});
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };

    Program program = CreateProgram(*device);
    EXPECT_EQ(create_error(program, CoreRange(core0), DataMovementProcessor::RISCV_0, NOC::RISCV_0_default), "");
    EXPECT_EQ(create_error(program, CoreRange(core1), DataMovementProcessor::RISCV_1, NOC::RISCV_1_default), "");
    // DM1 across both cores would share core1's DM1.
    EXPECT_NE(
        create_error(program, CoreRange(core0, core1), DataMovementProcessor::RISCV_1, NOC::RISCV_1_default)
            .find("Core Overlap"),
        std::string::npos);
    // DM1 is free on core0, DM0 on core1.
    EXPECT_EQ(create_error(program, CoreRange(core0), DataMovementProcessor::RISCV_1, NOC::RISCV_1_default), "");
    EXPECT_EQ(create_error(program, CoreRange(core1), DataMovementProcessor::RISCV_0, NOC::RISCV_0_default), "");
}

}  // namespace tt::tt_metal
