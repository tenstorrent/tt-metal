// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>

#include "fabric_fixture.hpp"
#include "impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

constexpr const char* kIndexedKernelPath =
    "tests/tt_metal/tt_fabric/fabric_router/kernels/named_compile_time_args_indexed_kernel.cpp";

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
        {"X1_TAIL", 9005},  // text before an empty prefix
        {"01_TAIL", 9006},  // leading zero with an empty prefix
        {"HEAD_1X", 9007},  // text after an empty suffix
        {"HEAD_01", 9008},  // leading zero with an empty suffix
        {"01", 9009},       // leading zero with an empty prefix and suffix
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
TEST_F(Fabric1DFixture, NamedCompileTimeArgsIndexed) {
    const auto& mesh_device = this->get_devices().at(0);
    const tt::tt_metal::CoreCoord core{0, 0};
    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const uint32_t num_channels = 11;

    tt::tt_metal::Program program = tt::tt_metal::CreateProgram();
    tt::tt_metal::CreateKernel(
        program,
        kIndexedKernelPath,
        core,
        tt::tt_metal::DataMovementConfig{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt::tt_metal::NOC::RISCV_0_default,
            .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}},
            .named_compile_args = make_indexed_named_args(num_channels)});

    tt::tt_metal::LaunchProgram(*mesh_device, std::move(program));

    std::vector<uint32_t> results;
    tt::tt_metal::slow_dispatch::ReadFromL1(
        *mesh_device, core, write_addr, (1 + 5 * num_channels) * sizeof(uint32_t), results);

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
TEST_F(Fabric1DFixture, NamedCompileTimeArgsIndexedMissingNameFailsToCompile) {
    const auto& mesh_device = this->get_devices().at(0);
    tt::tt_metal::Program program = tt::tt_metal::CreateProgram();

    // Every name the kernel reads except CH_10_VAL; CH_1_VAL, which shares its prefix, suffix and first digit, stays.
    auto named_args = make_indexed_named_args(11);
    named_args.erase("CH_10_VAL");

    tt::tt_metal::CreateKernel(
        program,
        kIndexedKernelPath,
        tt::tt_metal::CoreCoord{0, 0},
        tt::tt_metal::DataMovementConfig{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt::tt_metal::NOC::RISCV_0_default,
            .defines = {{"WRITE_ADDRESS", "0"}},
            .named_compile_args = named_args});

    // Only building is under test, so the kernel is compiled and never run.
    EXPECT_ANY_THROW(program.impl().compile(mesh_device.get()));
}

}  // namespace tt::tt_fabric::fabric_router_tests
