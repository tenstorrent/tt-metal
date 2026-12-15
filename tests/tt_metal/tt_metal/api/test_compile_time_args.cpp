// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <unistd.h>
#include <cstddef>
#include <cstdint>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <map>
#include <unordered_map>
#include <numeric>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "device_fixture.hpp"
#include "multi_device_fixture.hpp"
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

using namespace tt;
using namespace tt::tt_metal;
using CompileTimeArgsTest = MeshDevice1x1Fixture;

TEST_F(MeshDeviceFixture, TensixTestTwentyThousandCompileTimeArgs) {
    for (const auto& mesh_device : this->devices_) {
        CoreCoord core = {0, 0};
        auto& cq = mesh_device->mesh_command_queue(0);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord);

        const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

        const uint32_t num_compile_time_args = 20000;
        std::vector<uint32_t> compile_time_args(num_compile_time_args);
        std::iota(compile_time_args.begin(), compile_time_args.end(), 0);

        const KernelSpecName KERNEL{"compile_time_args_kernel"};

        // WH/BH pin the processor/NOC via config_1xx, which Quasar ignores.
        KernelSpec kernel_spec{
            .unique_id = KERNEL,
            .source = "tests/tt_metal/tt_metal/test_kernels/misc/compile_time_args_kernel.cpp",
            .compiler_options = {.defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}}},
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_0,
                            .noc = NOC::RISCV_0_default,
                        },
                },
        };
        // Positional compile-time varargs reach the compiler on its command line
        // (-DKERNEL_COMPILE_TIME_ARGS=...), as the Gen 1 compile_args did: that 20,000-value path is what this
        // test covers. The kernel sums kernel_compile_time_args at compile time.
        kernel_spec.advanced_options.compile_time_varargs = compile_time_args;
        WorkUnitSpec wu{
            .name = "main",
            .kernels = {KERNEL},
            .target_nodes = core,
        };
        ProgramSpec spec{
            .name = "twenty_thousand_compile_time_args",
            .kernels = {kernel_spec},
            .work_units = {wu},
        };
        Program program = Program(*mesh_device, spec);
        program.set_program_run_args(ProgramRunArgs{.kernel_run_args = {{.kernel = KERNEL}}});

        distributed::MeshWorkload workload;
        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        const std::vector<uint32_t> compile_time_args_expected{
            std::accumulate(compile_time_args.begin(), compile_time_args.end(), 0u)};

        std::vector<uint32_t> compile_time_args_actual;
        slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, sizeof(uint32_t), compile_time_args_actual);

        ASSERT_EQ(compile_time_args_actual, compile_time_args_expected);
    }
}

namespace test_compile_time_args_ns {

const char* const kLongArgName =
    "very_long_parameter_name_that_someone_could_potentially_use_to_try_to_break_the_kernel";
const char* const kUnderscoreArgName = "_leading_underscore_and_digits_0123456789";

// The four named compile-time args named_compile_time_args_kernel.cpp reads, in the order it writes them to L1.
const std::vector<std::pair<std::string, uint32_t>> kSentinelArgs = {
    {kUnderscoreArgName, 12}, {kLongArgName, 456}, {"buffer_size", 1024}, {"x", 3}};

// A Metal 2.0 ProgramSpec with one data-movement kernel on core (0, 0), which writes the four sentinel named
// compile-time args to write_addr.
ProgramSpec make_named_compile_time_args_spec(
    const KernelSpec::CompileTimeArgs& named_compile_time_args, uint32_t write_addr) {
    const KernelSpecName KERNEL{"named_compile_time_args_kernel"};
    return ProgramSpec{
        .name = "named_compile_time_args",
        .kernels = {KernelSpec{
            .unique_id = KERNEL,
            .source = "tests/tt_metal/tt_metal/test_kernels/misc/named_compile_time_args_kernel.cpp",
            .compiler_options = {.defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}}},
            .compile_time_args = named_compile_time_args,
            // WH/BH pin the processor/NOC via config_1xx, which Quasar ignores.
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_0,
                            .noc = NOC::RISCV_0_default,
                        },
                },
        }},
        .work_units = {WorkUnitSpec{
            .name = "main", .kernels = {KERNEL}, .target_nodes = NodeCoord{0, 0}}},
    };
}

// Runs the program of make_named_compile_time_args_spec and checks the four values the kernel wrote.
void run_and_check_sentinel_args(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const KernelSpec::CompileTimeArgs& named_compile_time_args) {
    CoreCoord core = {0, 0};
    auto& cq = mesh_device->mesh_command_queue(0);
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const auto spec = make_named_compile_time_args_spec(named_compile_time_args, write_addr);
    Program program = Program(*mesh_device, spec);
    program.set_program_run_args(ProgramRunArgs{.kernel_run_args = {{.kernel = spec.kernels.at(0).unique_id}}});

    distributed::MeshWorkload workload;
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, kSentinelArgs.size() * sizeof(uint32_t), results);

    ASSERT_EQ(results.size(), kSentinelArgs.size());
    for (size_t i = 0; i < kSentinelArgs.size(); i++) {
        ASSERT_EQ(results[i], kSentinelArgs[i].second)
            << "'" << kSentinelArgs[i].first << "' should be " << kSentinelArgs[i].second;
    }
}

}  // namespace test_compile_time_args_ns

// Named compile-time args (KernelSpec::compile_time_args) reach the kernel as compile-time constants, whatever
// their name looks like: a single character, a leading underscore with digits, or a very long name.
// A Metal 2.0 named arg becomes the kernel's `args::<name>` accessor, so its name must be a C++ identifier; names
// that are not (the Gen 1 string lookup accepted names such as "" and "!@#$%^&*()") are rejected when the
// program is made.
TEST_F(CompileTimeArgsTest, TensixTestNamedCompileTimeArgs) {
    auto mesh_device = get_mesh_device();
    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    KernelSpec::CompileTimeArgs named_compile_time_args;
    for (const auto& [name, value] : test_compile_time_args_ns::kSentinelArgs) {
        named_compile_time_args.emplace(name, value);
    }
    test_compile_time_args_ns::run_and_check_sentinel_args(mesh_device, named_compile_time_args);

    for (const std::string invalid_name : {"", "!@#$%^&*()", "0_leading_digit", "with space"}) {
        auto invalid_args = named_compile_time_args;
        invalid_args.emplace(invalid_name, 7u);
        EXPECT_ANY_THROW(Program(
            *mesh_device, test_compile_time_args_ns::make_named_compile_time_args_spec(invalid_args, write_addr)))
            << "'" << invalid_name << "' is not a valid named compile-time arg name";
    }
}

// A set of named compile-time args too large to fit in one argv element must still build and resolve correctly.
//
// The Gen 1 named-arg map used to be passed as -DKERNEL_COMPILE_TIME_ARG_MAP={...}, and a single argv element is
// capped at MAX_ARG_STRLEN (32 pages = 128 KB) no matter how the compiler is spawned. Whole-model
// fused ops emit thousands of long named args and cross that on the strength of this one define,
// which surfaced only as "posix_spawnp failed for .../riscv-tt-elf-g++: Argument list too long".
// The named args are now delivered as force-included generated headers, which have no size limit.
//
// The filler args exist purely to make the set oversized; the kernel reads the same four sentinel
// names as the test above, so a wrong or truncated set fails on the values rather than on the build.
//
// Regression test for tenstorrent/tt-blaze#2017 and tenstorrent/tt-blaze#3209.
TEST_F(CompileTimeArgsTest, TensixTestNamedCompileTimeArgsExceedingArgvLimit) {
    auto mesh_device = get_mesh_device();

    KernelSpec::CompileTimeArgs named_compile_time_args;
    for (const auto& [name, value] : test_compile_time_args_ns::kSentinelArgs) {
        named_compile_time_args.emplace(name, value);
    }

    // Keys shaped like a real fused op's, where every key repeats the op's naming scope (as C++ identifiers without
    // "__", which Metal 2.0 arg names must be). Sized to clear 128 KB of name/value text with margin so the test keeps
    // its teeth as the formatter evolves.
    const size_t max_arg_strlen = 32 * static_cast<size_t>(sysconf(_SC_PAGESIZE));
    size_t map_text_bytes = 0;
    for (size_t i = 0; map_text_bytes < 2 * max_arg_strlen; ++i) {
        std::string name = "oversized_named_ct_arg_map_filler_scope_attn_qkv_proj_mcast_" + std::to_string(i) +
                           "_execute_receiver_on_ncrisc_arg";
        map_text_bytes += name.size() + sizeof("{\"\",4294967295},");
        named_compile_time_args.emplace(std::move(name), static_cast<uint32_t>(i));
    }
    ASSERT_GT(map_text_bytes, max_arg_strlen);

    test_compile_time_args_ns::run_and_check_sentinel_args(mesh_device, named_compile_time_args);
}
