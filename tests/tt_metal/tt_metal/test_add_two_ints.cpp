// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <cstdint>
#include <array>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

using namespace tt;
using namespace tt::tt_metal;

////////////////////////////////////////////////////////////////////////////
// Runs the add_two_ints kernel on BRISC to add two ints in L1
// Result is read from L1
////////////////////////////////////////////////////////////////////////////
TEST_F(UnitMeshFixture, AddTwoInts) {
    uint32_t l1_unreserved_base = this->device().allocator()->get_base_allocator_addr(HalMemType::L1);

    auto device_range = distributed::MeshCoordinateRange(this->device().shape());

    const NodeCoord core{0, 0};
    constexpr std::array<uint32_t, 2> first_runtime_args = {101, 202};
    constexpr std::array<uint32_t, 2> second_runtime_args = {303, 606};

    const KernelSpecName ADD_KERNEL{"add_two_ints"};
    KernelSpec add_two_ints_spec{
        .unique_id = ADD_KERNEL,
        .source = "tests/tt_metal/tt_metal/test_kernels/misc/add_two_ints_named_args.cpp",
        .compile_time_args = {{"l1_address", l1_unreserved_base}},
        .runtime_arg_schema = {.runtime_arg_names = {"a", "b"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    },
            },
    };
    WorkUnitSpec wu{
        .name = "main",
        .kernels = {ADD_KERNEL},
        .target_nodes = core,
    };
    ProgramSpec spec{
        .name = "add_two_ints",
        .kernels = {add_two_ints_spec},
        .work_units = {wu},
    };

    distributed::MeshWorkload workload;
    workload.add_program(device_range, Program(this->device(), spec));
    Program& program = workload.get_programs().at(device_range);

    auto set_args = [&](const std::array<uint32_t, 2>& args) {
        ProgramRunArgs params;
        params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
            .kernel = ADD_KERNEL,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(core, {{"a", args[0]}, {"b", args[1]}}),
        }};
        program.set_program_run_args(params);
    };

    // First run
    set_args(first_runtime_args);
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), workload, /*blocking=*/true);

    std::vector<uint32_t> first_kernel_result;
    slow_dispatch::ReadFromL1(this->device(), core, l1_unreserved_base, sizeof(int), first_kernel_result);
    log_info(LogVerif, "first kernel result = {}", first_kernel_result[0]);

    // Second run with updated args
    set_args(second_runtime_args);
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), workload, /*blocking=*/true);

    std::vector<uint32_t> second_kernel_result;
    slow_dispatch::ReadFromL1(this->device(), core, l1_unreserved_base, sizeof(int), second_kernel_result);
    log_info(LogVerif, "second kernel result = {}", second_kernel_result[0]);

    // Validation
    uint32_t first_expected_result = first_runtime_args[0] + first_runtime_args[1];
    uint32_t second_expected_result = second_runtime_args[0] + second_runtime_args[1];
    log_info(
        LogVerif,
        "first expected result = {} second expected result = {}",
        first_expected_result,
        second_expected_result);

    EXPECT_EQ(first_kernel_result[0], first_expected_result);
    EXPECT_EQ(second_kernel_result[0], second_expected_result);
}
