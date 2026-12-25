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

namespace tt::tt_metal {

using namespace tt;

// Ensures we cannot create duplicate kernels
TEST_F(MeshDispatchFixture, TensixFailOnDuplicateKernelCreationDataflow) {
    for (const auto& device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        tt_metal::Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);

        CoreCoord compute_grid = device->compute_with_storage_grid_size();
        EXPECT_THROW(
            {
                tt_metal::CreateKernel(
                    program_,
                    "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy.cpp",
                    CoreRange(CoreCoord(0, 0), CoreCoord(compute_grid.x, compute_grid.y)),
                    DataMovementConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default});
                tt_metal::CreateKernel(
                    program_,
                    "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy.cpp",
                    CoreRange(CoreCoord(0, 0), CoreCoord(compute_grid.x, compute_grid.y)),
                    DataMovementConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default});
            },
            std::exception);
    }
}

TEST_F(MeshDispatchFixture, TensixFailOnDuplicateKernelCreationCompute) {
    for (const auto& device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        tt_metal::Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);

        CoreCoord compute_grid = device->compute_with_storage_grid_size();
        std::vector<uint32_t> compute_kernel_args = {};
        EXPECT_THROW(
            {
                tt_metal::CreateKernel(
                    program_,
                    "tests/tt_metal/tt_metal/test_kernels/compute/broadcast.cpp",
                    CoreRange(CoreCoord(0, 0), CoreCoord(compute_grid.x, compute_grid.y)),
                    ComputeConfig{
                        .math_fidelity = MathFidelity::HiFi4,
                        .fp32_dest_acc_en = false,
                        .math_approx_mode = false,
                        .compile_args = compute_kernel_args,
                        .opt_level = KernelBuildOptLevel::O3});
                tt_metal::CreateKernel(
                    program_,
                    "tests/tt_metal/tt_metal/test_kernels/compute/matmul.cpp",
                    CoreRange(CoreCoord(0, 0), CoreCoord(compute_grid.x, compute_grid.y)),
                    ComputeConfig{
                        .math_fidelity = MathFidelity::HiFi4,
                        .fp32_dest_acc_en = false,
                        .math_approx_mode = false,
                        .compile_args = compute_kernel_args,
                        .opt_level = KernelBuildOptLevel::O3});
            },
            std::exception);
    }
}

TEST_F(MeshDispatchFixture, TensixPassOnNormalKernelCreation) {
    for ([[maybe_unused]] const auto& mesh_device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        tt_metal::Program program = CreateProgram(*mesh_device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        std::vector<uint32_t> compute_kernel_args = {};
        EXPECT_NO_THROW({
            tt_metal::CreateKernel(
                program_,
                "tests/tt_metal/tt_metal/test_kernels/compute/broadcast.cpp",
                CoreCoord(1, 0),
                ComputeConfig{
                    .math_fidelity = MathFidelity::HiFi4,
                    .fp32_dest_acc_en = false,
                    .math_approx_mode = false,
                    .compile_args = compute_kernel_args,
                    .opt_level = KernelBuildOptLevel::O3});
            tt_metal::CreateKernel(
                program_,
                "tests/tt_metal/tt_metal/test_kernels/compute/matmul.cpp",
                CoreCoord(0, 0),
                ComputeConfig{
                    .math_fidelity = MathFidelity::HiFi4,
                    .fp32_dest_acc_en = false,
                    .math_approx_mode = false,
                    .compile_args = compute_kernel_args,
                    .opt_level = KernelBuildOptLevel::O3});
        });
    }
}

TEST_F(MeshDispatchFixture, TensixPassOnMixedOverlapKernelCreation) {
    for (const auto& device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        tt_metal::Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        CoreCoord compute_grid = device->compute_with_storage_grid_size();
        std::vector<uint32_t> compute_kernel_args = {};
        EXPECT_NO_THROW({
            tt_metal::CreateKernel(
                program_,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy.cpp",
                CoreRange(CoreCoord(0, 0), CoreCoord(compute_grid.x, compute_grid.y)),
                DataMovementConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default});
            tt_metal::CreateKernel(
                program_,
                "tests/tt_metal/tt_metal/test_kernels/compute/matmul.cpp",
                CoreRange(CoreCoord(0, 0), CoreCoord(compute_grid.x, compute_grid.y)),
                ComputeConfig{
                    .math_fidelity = MathFidelity::HiFi4,
                    .fp32_dest_acc_en = false,
                    .math_approx_mode = false,
                    .compile_args = compute_kernel_args,
                    .opt_level = KernelBuildOptLevel::O3});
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
