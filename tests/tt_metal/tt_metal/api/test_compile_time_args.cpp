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
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"

using namespace tt;
using namespace tt::tt_metal;
using CompileTimeArgsTest = MeshDevice1x1Fixture;

TEST_F(MeshDeviceFixture, TensixTestTwentyThousandCompileTimeArgs) {
    for (const auto& mesh_device : this->devices_) {
        CoreCoord core = {0, 0};
        auto& cq = mesh_device->mesh_command_queue();
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord);
        distributed::MeshWorkload workload;
        Program program = CreateProgram(*mesh_device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);

        const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

        const std::map<std::string, std::string>& defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}};

        const uint32_t num_compile_time_args = 20000;
        std::vector<uint32_t> compile_time_args(num_compile_time_args);
        std::iota(compile_time_args.begin(), compile_time_args.end(), 0);

        CreateKernel(
            program_,
            "tests/tt_metal/tt_metal/test_kernels/misc/compile_time_args_kernel.cpp",
            core,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
                .compile_args = compile_time_args,
                .defines = defines});
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        const std::vector<uint32_t> compile_time_args_expected{
            std::accumulate(compile_time_args.begin(), compile_time_args.end(), 0u)};

        std::vector<uint32_t> compile_time_args_actual;
        slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, sizeof(uint32_t), compile_time_args_actual);

        ASSERT_EQ(compile_time_args_actual, compile_time_args_expected);
    }
}

TEST_F(CompileTimeArgsTest, TensixTestNamedCompileTimeArgs) {
    auto mesh_device = get_mesh_device();
    CoreCoord core = {0, 0};
    auto& cq = mesh_device->mesh_command_queue();
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const std::map<std::string, std::string> defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}};

    const std::vector<uint32_t> compile_time_args = {12, 456, 1024, 3};
    const std::unordered_map<std::string, uint32_t> named_compile_time_args = {
        {"buffer_size", 1024},
        {"", 3},
        {"!@#$%^&*()", 12},
        {"very_long_parameter_name_that_someone_could_potentially_use_to_try_to_break_the_kernel", 456}};

    CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/misc/named_compile_time_args_kernel.cpp",
        core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = compile_time_args,
            .defines = defines,
            .named_compile_args = named_compile_time_args});
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, 4 * sizeof(uint32_t), results);

    ASSERT_EQ(results[0], compile_time_args[0]) << "'!@#$%^&*()' should be 12";
    ASSERT_EQ(results[1], compile_time_args[1])
        << "'very_long_parameter_name_that_someone_could_potentially_use_to_try_to_break_the_kernel' should be 456";
    ASSERT_EQ(results[2], compile_time_args[2]) << "'buffer_size' should be 1024";
    ASSERT_EQ(results[3], compile_time_args[3]) << "\"\" should be 3";
}

// A named CT arg map too large to fit in one argv element must still build and resolve correctly.
//
// The map used to be passed as -DKERNEL_COMPILE_TIME_ARG_MAP={...}, and a single argv element is
// capped at MAX_ARG_STRLEN (32 pages = 128 KB) no matter how the compiler is spawned. Whole-model
// fused ops emit thousands of long named args and cross that on the strength of this one define,
// which surfaced only as "posix_spawnp failed for .../riscv-tt-elf-g++: Argument list too long".
// The map is now delivered as a force-included generated header, which has no size limit.
//
// The filler args exist purely to make the map oversized; the kernel reads the same four sentinel
// names as the test above, so a wrong or truncated map fails on the values rather than on the build.
//
// Regression test for tenstorrent/tt-blaze#2017 and tenstorrent/tt-blaze#3209.
TEST_F(CompileTimeArgsTest, TensixTestNamedCompileTimeArgsExceedingArgvLimit) {
    auto mesh_device = get_mesh_device();
    CoreCoord core = {0, 0};
    auto& cq = mesh_device->mesh_command_queue();
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const std::map<std::string, std::string> defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}};

    const std::vector<uint32_t> compile_time_args = {12, 456, 1024, 3};
    std::unordered_map<std::string, uint32_t> named_compile_time_args = {
        {"buffer_size", 1024},
        {"", 3},
        {"!@#$%^&*()", 12},
        {"very_long_parameter_name_that_someone_could_potentially_use_to_try_to_break_the_kernel", 456}};

    // Keys shaped like a real fused op's, where every key repeats the op's naming scope. Sized to
    // clear 128 KB of map text with margin so the test keeps its teeth as the formatter evolves.
    const size_t max_arg_strlen = 32 * static_cast<size_t>(sysconf(_SC_PAGESIZE));
    size_t map_text_bytes = 0;
    for (size_t i = 0; map_text_bytes < 2 * max_arg_strlen; ++i) {
        std::string name = "oversized_named_ct_arg_map_filler_scope__attn__qkv_proj__mcast_" + std::to_string(i) +
                           ".execute_receiver_on_ncrisc_arg";
        map_text_bytes += name.size() + sizeof("{\"\",4294967295},");
        named_compile_time_args.emplace(std::move(name), static_cast<uint32_t>(i));
    }
    ASSERT_GT(map_text_bytes, max_arg_strlen);

    CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/misc/named_compile_time_args_kernel.cpp",
        core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = compile_time_args,
            .defines = defines,
            .named_compile_args = named_compile_time_args});
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, 4 * sizeof(uint32_t), results);

    ASSERT_EQ(results[0], compile_time_args[0]) << "'!@#$%^&*()' should be 12";
    ASSERT_EQ(results[1], compile_time_args[1])
        << "'very_long_parameter_name_that_someone_could_potentially_use_to_try_to_break_the_kernel' should be 456";
    ASSERT_EQ(results[2], compile_time_args[2]) << "'buffer_size' should be 1024";
    ASSERT_EQ(results[3], compile_time_args[3]) << "\"\" should be 3";
}

namespace {

constexpr const char* kIndexedKernelPath =
    "tests/tt_metal/tt_metal/test_kernels/misc/named_compile_time_args_indexed_kernel.cpp";

// For i in [0, num_channels): CH_{i}_VAL = 100 + i, {i}_TAIL = 200 + i (empty prefix), HEAD_{i} = 300 + i (empty
// suffix) and {i} = 400 + i (both empty). The other names are near misses of those, which no lookup may match.
std::unordered_map<std::string, uint32_t> make_indexed_named_args(uint32_t num_channels) {
    std::unordered_map<std::string, uint32_t> named_args = {
        // The kernel's array length, read with get_named_compile_time_arg_val.
        {"NUM_CH", num_channels},
        // Near misses of CH_{i}_VAL: a prefix and suffix that are both set.
        {"CH_01_VAL", 9001},   // leading zero
        {"CH_1_VALUE", 9002},  // longer suffix
        {"XCH_1_VAL", 9003},   // longer prefix
        {"CH_1_VAL_X", 9004},  // text after the suffix
        // Near misses of {i}_TAIL, HEAD_{i} and {i}: an empty prefix, suffix or both.
        {"X1_TAIL", 9005},     // text before an empty prefix
        {"01_TAIL", 9006},     // leading zero with an empty prefix
        {"HEAD_1X", 9007},     // text after an empty suffix
        {"HEAD_01", 9008},     // leading zero with an empty suffix
        {"01", 9009},          // leading zero with an empty prefix and suffix
    };
    for (uint32_t i = 0; i < num_channels; i++) {
        const std::string index = std::to_string(i);
        // Prefix and suffix both set: read by named_ct_arg_array, named_ct_arg_array_if and get_named_ct_arg_indexed.
        named_args.emplace("CH_" + index + "_VAL", 100 + i);
        // Empty prefix.
        named_args.emplace(index + "_TAIL", 200 + i);
        // Empty suffix.
        named_args.emplace("HEAD_" + index, 300 + i);
        // Empty prefix and suffix.
        named_args.emplace(index, 400 + i);
    }
    return named_args;
}

}  // namespace

// Eleven channels so that CH_1_VAL and CH_10_VAL are both present and each index reads its own value. The masked read
// (named_ct_arg_array_if, offset 1) takes CH_{i + 1}_VAL at even i below 10 and the fill value (0xFFFFFFFF) elsewhere;
// at i = 10 it would need CH_11_VAL, which is not passed, so the kernel builds only if the indices the mask leaves out
// are not looked up. The same eleven indices are also read with an empty prefix, an empty suffix and both empty, where
// only the name's length keeps index 1 from matching the names for index 10.
TEST_F(CompileTimeArgsTest, TensixTestNamedCompileTimeArgsIndexed) {
    auto mesh_device = get_mesh_device();
    CoreCoord core = {0, 0};
    auto& cq = mesh_device->mesh_command_queue();
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
    const uint32_t num_channels = 11;

    CreateKernel(
        program_,
        kIndexedKernelPath,
        core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}},
            .named_compile_args = make_indexed_named_args(num_channels)});
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, (1 + 5 * num_channels) * sizeof(uint32_t), results);

    // The kernel read NUM_CH by name.
    ASSERT_EQ(results[0], num_channels);
    for (uint32_t i = 0; i < num_channels; i++) {
        // named_ct_arg_array: index i reads CH_{i}_VAL, not a near miss or another index's name (CH_10_VAL for 1).
        EXPECT_EQ(results[1 + i], 100 + i) << "CH_" << i << "_VAL";
        // named_ct_arg_array_if with index_offset 1: CH_{i + 1}_VAL where the mask takes i, the fill value elsewhere.
        const bool present = i % 2 == 0 && i + 1 < num_channels;
        EXPECT_EQ(results[1 + num_channels + i], present ? 100 + i + 1 : 0xFFFFFFFF) << "masked index " << i;
        // named_ct_arg_array("", "_TAIL"): an empty prefix.
        EXPECT_EQ(results[1 + 2 * num_channels + i], 200 + i) << i << "_TAIL";
        // named_ct_arg_array("HEAD_", ""): an empty suffix.
        EXPECT_EQ(results[1 + 3 * num_channels + i], 300 + i) << "HEAD_" << i;
        // named_ct_arg_array("", ""): an empty prefix and suffix, so the name is the index alone.
        EXPECT_EQ(results[1 + 4 * num_channels + i], 400 + i) << i;
    }
}

// With CH_10_VAL left out, reading index 10 must fail the build rather than match CH_1_VAL.
TEST_F(CompileTimeArgsTest, TensixTestNamedCompileTimeArgsIndexedMissingNameFailsToCompile) {
    auto mesh_device = get_mesh_device();
    Program program = CreateProgram(*mesh_device);

    // Every name the kernel reads except CH_10_VAL; CH_1_VAL, which shares its prefix, suffix and first digit, stays.
    auto named_args = make_indexed_named_args(11);
    named_args.erase("CH_10_VAL");

    CreateKernel(
        program,
        kIndexedKernelPath,
        CoreCoord{0, 0},
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .defines = {{"WRITE_ADDRESS", "0"}},
            .named_compile_args = named_args});

    // Only building is under test, so the kernel is compiled and never run.
    EXPECT_ANY_THROW(program.impl().compile(mesh_device.get()));
}
