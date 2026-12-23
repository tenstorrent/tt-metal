// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Tests for named args (CT and RT) with generated header.
//
// Verifies:
// 1. Named common runtime args delivered via blaze_rt_args::get<>()
// 2. Named per-core runtime args deliver different values per core
// 3. Named compile-time args accessible via blaze_ct_args:: namespace

#include <gtest/gtest.h>
#include "quasar_skip.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "device_fixture.hpp"
#include "multi_device_fixture.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "tt_metal/impl/experimental/blaze/named_kernel_args_impl.hpp"
#include "tt_metal/impl/kernels/kernel.hpp"

using namespace tt;
using namespace tt::tt_metal;
using NamedArgsTest = MeshDevice1x1Fixture;

constexpr const char* kBlazeNamedArgsAreGen1Only = "Blaze named kernel args are not supported on Quasar.";

TEST_F(NamedArgsTest, TensixTestNamedCommonAndPerCoreRuntimeArgs) {
    SKIP_ON_QUASAR(kBlazeNamedArgsAreGen1Only);
    auto mesh_device = get_mesh_device();
    auto& cq = mesh_device->mesh_command_queue(0);
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    CoreCoord core0 = {0, 0};
    CoreCoord core1 = {1, 0};
    CoreRangeSet cores = std::set<CoreRange>({CoreRange(core0, core1)});

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const uint32_t expected_marker = 0xCAFE;
    const uint32_t core0_idx = 10;
    const uint32_t core1_idx = 20;

    KernelDescriptor kernel = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
        .core_ranges = cores,
        .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}},
        .blaze_named_args =
            {
                .named_compile_time_args = {{"my_kernel.param_a", 0}, {"my_kernel.param_b", 0}},
                .named_common_runtime_args = {{"my_kernel.marker", expected_marker}},
                .named_per_core_runtime_args = {{"my_kernel.core_idx", {{core0, core0_idx}, {core1, core1_idx}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };

    distributed::MeshWorkload workload;
    Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel}});
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> results_core0;
    slow_dispatch::ReadFromL1(*mesh_device, core0, write_addr, 2 * sizeof(uint32_t), results_core0);
    std::vector<uint32_t> results_core1;
    slow_dispatch::ReadFromL1(*mesh_device, core1, write_addr, 2 * sizeof(uint32_t), results_core1);

    EXPECT_EQ(results_core0[0], expected_marker) << "Core (0,0): marker should be 0xCAFE";
    EXPECT_EQ(results_core1[0], expected_marker) << "Core (1,0): marker should be 0xCAFE";
    EXPECT_EQ(results_core0[1], core0_idx) << "Core (0,0): core_idx should be 10";
    EXPECT_EQ(results_core1[1], core1_idx) << "Core (1,0): core_idx should be 20";
}

TEST_F(NamedArgsTest, TensixTestNamedArrayRuntimeArgs) {
    SKIP_ON_QUASAR(kBlazeNamedArgsAreGen1Only);
    auto mesh_device = get_mesh_device();
    auto& cq = mesh_device->mesh_command_queue(0);
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    CoreCoord core = {0, 0};
    CoreRangeSet cores = std::set<CoreRange>({CoreRange(core, core)});

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const uint32_t prefix_val = 10;
    const std::vector<uint32_t> array_data = {100, 200, 300, 400};
    const uint32_t num_elements = static_cast<uint32_t>(array_data.size());

    // Expected: prefix + sum(array_data) = 10 + 100 + 200 + 300 + 400 = 1010
    uint32_t expected_sum = prefix_val;
    for (auto v : array_data) {
        expected_sum += v;
    }

    KernelDescriptor kernel = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_array_runtime_args_kernel.cpp",
        .core_ranges = cores,
        .defines =
            {
                {"WRITE_ADDRESS", std::to_string(write_addr)},
                {"NUM_ELEMENTS", std::to_string(num_elements)},
            },
        // Scalar named common RT arg
        .blaze_named_args =
            {
                .named_common_runtime_args = {{"my_kernel.prefix", prefix_val}},
                // Array named common RT arg
                .named_common_runtime_arg_arrays = {{"my_kernel.data", array_data}},
            },
        .config = DataMovementConfigDescriptor{},
    };

    distributed::MeshWorkload workload;
    Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel}});
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, sizeof(uint32_t), results);

    EXPECT_EQ(results[0], expected_sum) << "Sum should be prefix(" << prefix_val << ") + sum(data) = " << expected_sum
                                        << ", got " << results[0];
}

// Both header channels must remain usable together on the data-movement path.
TEST_F(NamedArgsTest, TensixTestNamedCompileTimeArgs) {
    SKIP_ON_QUASAR(kBlazeNamedArgsAreGen1Only);
    auto mesh_device = get_mesh_device();
    auto& cq = mesh_device->mesh_command_queue(0);
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    CoreCoord core = {0, 0};
    CoreRangeSet cores = std::set<CoreRange>({CoreRange(core, core)});

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const uint32_t param_a = 42;
    const uint32_t param_b = 0xBEEF;
    const uint32_t legacy_param = 0xCAFE;

    KernelDescriptor kernel = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
        .core_ranges = cores,
        .named_compile_time_args = {{"legacy_param", legacy_param}},
        .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}, {"TEST_LEGACY_NAMED_CT_ARGS", "1"}},
        .blaze_named_args =
            {
                .named_compile_time_args = {{"my_kernel.param_a", param_a}, {"my_kernel.param_b", param_b}},
                .named_common_runtime_args = {{"my_kernel.marker", 0}},
                .named_per_core_runtime_args = {{"my_kernel.core_idx", {{core, 0}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };

    distributed::MeshWorkload workload;
    Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel}});
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, 5 * sizeof(uint32_t), results);

    EXPECT_EQ(results[2], param_a) << "blaze_ct_args::my_kernel::param_a should be 42";
    EXPECT_EQ(results[3], param_b) << "blaze_ct_args::my_kernel::param_b should be 0xBEEF";
    EXPECT_EQ(results[4], legacy_param);
}

TEST_F(NamedArgsTest, TensixTestNamedPerCoreArrayRuntimeArgs) {
    SKIP_ON_QUASAR(kBlazeNamedArgsAreGen1Only);
    auto mesh_device = get_mesh_device();
    auto& cq = mesh_device->mesh_command_queue(0);
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    CoreCoord core0 = {0, 0};
    CoreCoord core1 = {1, 0};
    CoreRangeSet cores = std::set<CoreRange>({CoreRange(core0, core1)});

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const std::vector<uint32_t> core0_weights = {10, 20, 30};
    const std::vector<uint32_t> core1_weights = {100, 200, 300};
    const uint32_t num_elements = static_cast<uint32_t>(core0_weights.size());

    uint32_t expected_sum_core0 = 0;
    for (auto v : core0_weights) {
        expected_sum_core0 += v;
    }
    uint32_t expected_sum_core1 = 0;
    for (auto v : core1_weights) {
        expected_sum_core1 += v;
    }

    KernelDescriptor kernel = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_per_core_array_runtime_args_kernel.cpp",
        .core_ranges = cores,
        .defines =
            {
                {"WRITE_ADDRESS", std::to_string(write_addr)},
                {"NUM_ELEMENTS", std::to_string(num_elements)},
            },
        .blaze_named_args =
            {
                .named_per_core_runtime_arg_arrays =
                    {{"my_kernel.weights", {{core0, core0_weights}, {core1, core1_weights}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };

    distributed::MeshWorkload workload;
    Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel}});
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> results_core0;
    slow_dispatch::ReadFromL1(*mesh_device, core0, write_addr, sizeof(uint32_t), results_core0);
    std::vector<uint32_t> results_core1;
    slow_dispatch::ReadFromL1(*mesh_device, core1, write_addr, sizeof(uint32_t), results_core1);

    EXPECT_EQ(results_core0[0], expected_sum_core0)
        << "Core (0,0): sum should be " << expected_sum_core0 << ", got " << results_core0[0];
    EXPECT_EQ(results_core1[0], expected_sum_core1)
        << "Core (1,0): sum should be " << expected_sum_core1 << ", got " << results_core1[0];
}

// Verifies that TRISC kernels can use the force-included legacy CT map together with
// the Blaze header included by build_trisc_prolog. Both values must reach device L1.
TEST_F(NamedArgsTest, TensixTestMixedNamedCompileTimeArgsComputeKernel) {
    SKIP_ON_QUASAR(kBlazeNamedArgsAreGen1Only);
    auto mesh_device = get_mesh_device();
    auto& cq = mesh_device->mesh_command_queue(0);
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    CoreCoord core = {0, 0};
    CoreRangeSet cores = std::set<CoreRange>({CoreRange(core, core)});

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const uint32_t param_a = 42;
    const uint32_t param_b = 0xBEEF;
    const uint32_t legacy_param = 0xCAFE;

    KernelDescriptor kernel = {
        .kernel_source =
            "tests/tt_metal/tt_metal/test_kernels/compute/blaze_named_compile_time_args_compute_kernel.cpp",
        .core_ranges = cores,
        .named_compile_time_args = {{"legacy_param", legacy_param}},
        .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}},
        .blaze_named_args =
            {.named_compile_time_args = {{"my_kernel.param_a", param_a}, {"my_kernel.param_b", param_b}}},
        .config = ComputeConfigDescriptor{},
    };

    distributed::MeshWorkload workload;
    Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel}});
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, 3 * sizeof(uint32_t), results);

    EXPECT_EQ(results[0], param_a) << "blaze_ct_args::my_kernel::param_a should be 42 (compute path)";
    EXPECT_EQ(results[1], param_b) << "blaze_ct_args::my_kernel::param_b should be 0xBEEF (compute path)";
    EXPECT_EQ(results[2], legacy_param) << "legacy named compile-time arg should remain available";
}

// Test 1: Mixed positional + named args coexist in the same kernel.
// Positional per-core and common RT args are set via runtime_args / common_runtime_args;
// named per-core and common RT args are set via named_*_runtime_args. The merge logic in
// program.cpp appends named values after positional ones. This verifies the index mapping
// is correct: positional at [0..N-1], named at [N..].
TEST_F(NamedArgsTest, TensixTestMixedPositionalAndNamedRuntimeArgs) {
    SKIP_ON_QUASAR(kBlazeNamedArgsAreGen1Only);
    auto mesh_device = get_mesh_device();
    auto& cq = mesh_device->mesh_command_queue(0);
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    CoreCoord core = {0, 0};
    CoreRangeSet cores = std::set<CoreRange>({CoreRange(core, core)});

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const uint32_t positional_per_core = 111;
    const uint32_t positional_common = 222;
    const uint32_t named_per_core_val = 333;
    const uint32_t named_common_val = 444;

    KernelDescriptor kernel = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_mixed_positional_named_args_kernel.cpp",
        .core_ranges = cores,
        .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}},
        // Positional per-core RT arg (index 0)
        .runtime_args = {{{core, {positional_per_core}}}},
        // Positional common RT arg (index 0)
        .common_runtime_args = {positional_common},
        // Named common RT arg (appended after positional common → index 1)
        .blaze_named_args =
            {
                .named_common_runtime_args = {{"my_kernel.named_common", named_common_val}},
                // Named per-core RT arg (appended after positional per-core → index 1)
                .named_per_core_runtime_args = {{"my_kernel.named_per_core", {{core, named_per_core_val}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };

    distributed::MeshWorkload workload;
    Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel}});
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, 4 * sizeof(uint32_t), results);

    EXPECT_EQ(results[0], positional_per_core) << "Positional per-core RT arg at index 0";
    EXPECT_EQ(results[1], positional_common) << "Positional common RT arg at index 0";
    EXPECT_EQ(results[2], named_per_core_val) << "Named per-core RT arg (after positional)";
    EXPECT_EQ(results[3], named_common_val) << "Named common RT arg (after positional)";
}

// Test 2a: The legacy field still accepts repeated names with the same value.
TEST_F(NamedArgsTest, TensixTestLegacyCTArgDedupSameValue) {
    SKIP_ON_QUASAR(kBlazeNamedArgsAreGen1Only);
    auto mesh_device = get_mesh_device();
    auto& cq = mesh_device->mesh_command_queue(0);
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    CoreCoord core = {0, 0};
    CoreRangeSet cores = std::set<CoreRange>({CoreRange(core, core)});

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    const uint32_t param_a = 42;
    const uint32_t param_b = 0xBEEF;

    KernelDescriptor kernel = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
        .core_ranges = cores,
        // Duplicate param_a with the same value — should be silently deduplicated
        .named_compile_time_args =
            {{"my_kernel.param_a", param_a}, {"my_kernel.param_b", param_b}, {"my_kernel.param_a", param_a}},
        .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}},
        .blaze_named_args =
            {
                .named_common_runtime_args = {{"my_kernel.marker", 0}},
                .named_per_core_runtime_args = {{"my_kernel.core_idx", {{core, 0}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };

    distributed::MeshWorkload workload;
    Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel}});
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, core, write_addr, 4 * sizeof(uint32_t), results);

    EXPECT_EQ(results[2], param_a) << "Deduplicated blaze_ct_args::my_kernel::param_a should be 42";
    EXPECT_EQ(results[3], param_b) << "blaze_ct_args::my_kernel::param_b should be 0xBEEF";
}

// Test 2b: CT arg redefinition with conflicting values fails.
// Two entries with the same name but different values should TT_FATAL.
TEST_F(NamedArgsTest, TensixTestCTArgConflictFails) {
    SKIP_ON_QUASAR(kBlazeNamedArgsAreGen1Only);
    auto mesh_device = get_mesh_device();
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    CoreCoord core = {0, 0};
    CoreRangeSet cores = std::set<CoreRange>({CoreRange(core, core)});

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    KernelDescriptor kernel = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
        .core_ranges = cores,
        // Same name, conflicting values — should fatal
        .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}},
        .blaze_named_args =
            {
                .named_compile_time_args = {{"my_kernel.param_a", 42}, {"my_kernel.param_a", 99}},
                .named_common_runtime_args = {{"my_kernel.marker", 0}},
                .named_per_core_runtime_args = {{"my_kernel.core_idx", {{core, 0}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };

    EXPECT_THROW(Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel}}), std::exception);
}

// Test 3: Invalid named arg identifiers fail during Program construction.
// Names must be valid C++ identifiers (alpha/underscore start, alphanumeric/underscore rest).
TEST_F(NamedArgsTest, TensixTestInvalidIdentifierFails) {
    SKIP_ON_QUASAR(kBlazeNamedArgsAreGen1Only);
    auto mesh_device = get_mesh_device();
    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    CoreCoord core = {0, 0};
    CoreRangeSet cores = std::set<CoreRange>({CoreRange(core, core)});

    const uint32_t write_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    // Invalid namespace: starts with a digit
    KernelDescriptor kernel_bad_ns = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
        .core_ranges = cores,
        .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}},
        .blaze_named_args =
            {
                .named_compile_time_args = {{"123bad.field", 1}},
                .named_common_runtime_args = {{"123bad.marker", 0}},
                .named_per_core_runtime_args = {{"123bad.core_idx", {{core, 0}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };

    EXPECT_THROW(Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel_bad_ns}}), std::exception);

    // Invalid field: contains a hyphen
    KernelDescriptor kernel_bad_field = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
        .core_ranges = cores,
        .defines = {{"WRITE_ADDRESS", std::to_string(write_addr)}},
        .blaze_named_args =
            {
                .named_compile_time_args = {{"my_kernel.bad-field", 1}},
                .named_common_runtime_args = {{"my_kernel.marker", 0}},
                .named_per_core_runtime_args = {{"my_kernel.core_idx", {{core, 0}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };

    EXPECT_THROW(Program program(*get_mesh_device(), ProgramDescriptor{.kernels = {kernel_bad_field}}), std::exception);
}

// ============================================================================
// Descriptor program-cache HIT regression: named VALUES must not go stale.
//
// The descriptor hashers intentionally hash only the named-arg SCHEMA (see
// test_blaze_named_args_hashing.cpp), so two invocations with the same schema
// but different named values land on the SAME cached program.  On a hit the
// framework re-applies runtime args via apply_descriptor_runtime_args()
// (mesh_device_operation_adapter.hpp); before the fix that copied only the
// positional KernelDescriptor::runtime_args/common_runtime_args, silently
// keeping the first invocation's named scalars and arrays.
//
// Reproduced host-side (no device, plain TEST): Program{desc_v1} plays the
// cache miss and apply_descriptor_runtime_args(program, desc_v2) plays the
// hit; GetRuntimeArgs/GetCommonRuntimeArgs then expose exactly the values the
// device would read on the second enqueue.
// ============================================================================

namespace {

// One kernel on two cores with all four named-RT-arg variants plus positional
// args.  The schema (names, array lengths, dispatch kinds, order) is fixed;
// `base` shifts every runtime VALUE, so two invocations share a cache hash
// but carry different data.
KernelDescriptor blaze_cache_hit_kernel(const CoreCoord& core0, const CoreCoord& core1, uint32_t base) {
    return KernelDescriptor{
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
        .core_ranges = CoreRangeSet(std::set<CoreRange>({CoreRange(core0, core1)})),
        .runtime_args = {{core0, {base + 1}}, {core1, {base + 2}}},
        .common_runtime_args = {base + 3},
        .blaze_named_args =
            {
                .named_common_runtime_args = {{"my_kernel.marker", base + 4}},
                .named_per_core_runtime_args = {{"my_kernel.core_idx", {{core0, base + 5}, {core1, base + 6}}}},
                .named_common_runtime_arg_arrays = {{"my_kernel.data", {base + 7, base + 8}}},
                .named_per_core_runtime_arg_arrays =
                    {{"my_kernel.weights", {{core0, {base + 9, base + 10}}, {core1, {base + 11, base + 12}}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };
}

// Asserts the merged layout for the descriptor built with `base`: positional
// slots first, then named scalars, then named arrays.
void blaze_expect_cache_hit_values(
    const Program& program, const CoreCoord& core0, const CoreCoord& core1, uint32_t base) {
    const auto& core0_args = GetRuntimeArgs(program, 0, core0);
    const auto& core1_args = GetRuntimeArgs(program, 0, core1);
    const auto& common_args = GetCommonRuntimeArgs(program, 0);
    ASSERT_EQ(core0_args.size(), 4u);
    ASSERT_EQ(core1_args.size(), 4u);
    ASSERT_EQ(common_args.size(), 4u);

    EXPECT_EQ(core0_args[0], base + 1) << "core0 positional per-core arg";
    EXPECT_EQ(core0_args[1], base + 5) << "core0 named per-core scalar (after positional)";
    EXPECT_EQ(core0_args[2], base + 9) << "core0 named per-core array[0]";
    EXPECT_EQ(core0_args[3], base + 10) << "core0 named per-core array[1]";

    EXPECT_EQ(core1_args[0], base + 2) << "core1 positional per-core arg";
    EXPECT_EQ(core1_args[1], base + 6) << "core1 named per-core scalar (after positional)";
    EXPECT_EQ(core1_args[2], base + 11) << "core1 named per-core array[0]";
    EXPECT_EQ(core1_args[3], base + 12) << "core1 named per-core array[1]";

    EXPECT_EQ(common_args[0], base + 3) << "positional common arg";
    EXPECT_EQ(common_args[1], base + 4) << "named common scalar (after positional)";
    EXPECT_EQ(common_args[2], base + 7) << "named common array[0]";
    EXPECT_EQ(common_args[3], base + 8) << "named common array[1]";
}

}  // namespace

namespace {

// Programs are bound to a MetalEnv. The CPU tests below build Programs but never run them, so they
// get a mock MetalEnv's mesh device and stay hardware-free.
struct MockMesh {
    MetalEnv env{{.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)}};
    std::shared_ptr<distributed::MeshDevice> device =
        distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig(distributed::MeshShape(1)));
};

}  // namespace

TEST(NamedArgsDescriptorCacheHit, CPU_SameSchemaDifferentValuesShareProgramHash) {
    // Premise of the staleness bug (and of the regression test below): the two
    // invocations must land on the SAME cache entry.  Values are deliberately
    // excluded from the schema hash; if that ever changes, this test fails first
    // and the tests below lose their meaning.
    const CoreCoord core0{0, 0};
    const CoreCoord core1{1, 0};
    ProgramDescriptor desc_v1{.kernels = {blaze_cache_hit_kernel(core0, core1, 0)}};
    ProgramDescriptor desc_v2{.kernels = {blaze_cache_hit_kernel(core0, core1, 1000)}};
    EXPECT_EQ(std::hash<ProgramDescriptor>{}(desc_v1), std::hash<ProgramDescriptor>{}(desc_v2))
        << "Same named-arg schema with different values must share a program-cache hash";
}

TEST(NamedArgsDescriptorCacheHit, CPU_NamedValuesReappliedOnCacheHit) {
    const CoreCoord core0{0, 0};
    const CoreCoord core1{1, 0};
    ProgramDescriptor desc_v1{.kernels = {blaze_cache_hit_kernel(core0, core1, 0)}};
    ProgramDescriptor desc_v2{.kernels = {blaze_cache_hit_kernel(core0, core1, 1000)}};
    ASSERT_EQ(std::hash<ProgramDescriptor>{}(desc_v1), std::hash<ProgramDescriptor>{}(desc_v2))
        << "Test premise: both invocations target the same cache entry";

    // "Cache miss": first invocation constructs the program; process_named_args
    // merges the named values after the positional slots.
    MockMesh mock;
    Program program{*mock.device, desc_v1};
    blaze_expect_cache_hit_values(program, core0, core1, 0);

    // "Cache hit": second invocation, same schema, new values — exactly the
    // framework's slow cache-hit path.  The program must observe desc_v2's values.
    apply_descriptor_runtime_args(program, desc_v2);
    blaze_expect_cache_hit_values(program, core0, core1, 1000);
}

TEST(NamedArgsDescriptorCacheHit, CPU_NamedOnlyValuesReappliedOnCacheHit) {
    // No positional args at all: before the fix, apply_descriptor_runtime_args had
    // nothing to copy for this descriptor, so EVERY named value stayed frozen at the
    // first invocation's.  Covers all four named-RT-arg variants in this configuration.
    const CoreCoord core{0, 0};
    auto make_kernel =
        [&core](
            uint32_t prefix, uint32_t core_idx, uint32_t weight0, uint32_t weight1, uint32_t data0, uint32_t data1) {
            return KernelDescriptor{
                .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
                .core_ranges = CoreRangeSet(std::set<CoreRange>({CoreRange(core)})),
                .blaze_named_args =
                    {
                        .named_common_runtime_args = {{"my_kernel.prefix", prefix}},
                        .named_per_core_runtime_args = {{"my_kernel.core_idx", {{core, core_idx}}}},
                        .named_common_runtime_arg_arrays = {{"my_kernel.data", {data0, data1}}},
                        .named_per_core_runtime_arg_arrays = {{"my_kernel.weights", {{core, {weight0, weight1}}}}},
                    },
                .config = DataMovementConfigDescriptor{},
            };
        };
    ProgramDescriptor desc_v1{.kernels = {make_kernel(10, 1, 5, 6, 100, 200)}};
    ProgramDescriptor desc_v2{.kernels = {make_kernel(20, 2, 7, 8, 300, 400)}};
    ASSERT_EQ(std::hash<ProgramDescriptor>{}(desc_v1), std::hash<ProgramDescriptor>{}(desc_v2))
        << "Test premise: both invocations target the same cache entry";

    MockMesh mock;
    Program program{*mock.device, desc_v1};
    apply_descriptor_runtime_args(program, desc_v2);

    const auto& per_core_args = GetRuntimeArgs(program, 0, core);
    const auto& common_args = GetCommonRuntimeArgs(program, 0);
    ASSERT_EQ(per_core_args.size(), 3u);
    ASSERT_EQ(common_args.size(), 3u);
    EXPECT_EQ(per_core_args[0], 2u) << "named per-core scalar must be desc_v2's value";
    EXPECT_EQ(per_core_args[1], 7u) << "named per-core array[0] must be desc_v2's value";
    EXPECT_EQ(per_core_args[2], 8u) << "named per-core array[1] must be desc_v2's value";
    EXPECT_EQ(common_args[0], 20u) << "named common scalar must be desc_v2's value";
    EXPECT_EQ(common_args[1], 300u) << "named common array[0] must be desc_v2's value";
    EXPECT_EQ(common_args[2], 400u) << "named common array[1] must be desc_v2's value";
}

TEST(NamedArgsDescriptorCacheHit, CPU_RepeatedCacheHitsKeepReapplyingValues) {
    // Repeated same-schema invocations are the production norm.  The patch must be a
    // pure function of the current descriptor on EVERY hit — a works-once or otherwise
    // stateful re-application (e.g. one that corrupts sizes or skips later hits) must
    // not slip through.
    const CoreCoord core0{0, 0};
    const CoreCoord core1{1, 0};
    ProgramDescriptor desc_v1{.kernels = {blaze_cache_hit_kernel(core0, core1, 0)}};
    ProgramDescriptor desc_v2{.kernels = {blaze_cache_hit_kernel(core0, core1, 1000)}};
    ProgramDescriptor desc_v3{.kernels = {blaze_cache_hit_kernel(core0, core1, 2000)}};
    ASSERT_EQ(std::hash<ProgramDescriptor>{}(desc_v1), std::hash<ProgramDescriptor>{}(desc_v3))
        << "Test premise: all invocations target the same cache entry";

    MockMesh mock;
    Program program{*mock.device, desc_v1};
    apply_descriptor_runtime_args(program, desc_v2);
    blaze_expect_cache_hit_values(program, core0, core1, 1000);

    apply_descriptor_runtime_args(program, desc_v3);
    blaze_expect_cache_hit_values(program, core0, core1, 2000);
}

TEST(NamedArgsDescriptorCacheHit, CPU_MultipleNamedArgsPerVariantReappliedOnCacheHit) {
    // Two entries per variant (arrays of different lengths) pack into adjacent slots
    // in declaration order: positional, then scalars, then arrays.  Every packed
    // offset must be re-applied on a cache hit, not just the first named slot.
    const CoreCoord core{0, 0};
    auto make_kernel = [&core](uint32_t base) {
        return KernelDescriptor{
            .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
            .core_ranges = CoreRangeSet(std::set<CoreRange>({CoreRange(core)})),
            .runtime_args = {{core, {base + 11}}},
            .common_runtime_args = {base + 1},
            .blaze_named_args =
                {
                    .named_common_runtime_args = {{"my_kernel.a", base + 2}, {"my_kernel.b", base + 3}},
                    .named_per_core_runtime_args =
                        {{"my_kernel.c", {{core, base + 12}}}, {"my_kernel.d", {{core, base + 13}}}},
                    .named_common_runtime_arg_arrays =
                        {{"my_kernel.e", {base + 4, base + 5}}, {"my_kernel.f", {base + 6, base + 7, base + 8}}},
                    .named_per_core_runtime_arg_arrays =
                        {{"my_kernel.g", {{core, {base + 14, base + 15}}}},
                         {"my_kernel.h", {{core, {base + 16, base + 17, base + 18}}}}},
                },
            .config = DataMovementConfigDescriptor{},
        };
    };
    ProgramDescriptor desc_v1{.kernels = {make_kernel(0)}};
    ProgramDescriptor desc_v2{.kernels = {make_kernel(1000)}};
    ASSERT_EQ(std::hash<ProgramDescriptor>{}(desc_v1), std::hash<ProgramDescriptor>{}(desc_v2))
        << "Test premise: both invocations target the same cache entry";

    // Merged layouts (8 slots each):
    //   common:   [pos, a, b, e0, e1, f0, f1, f2] = base + [1..8]
    //   per-core: [pos, c, d, g0, g1, h0, h1, h2] = base + [11..18]
    auto expect_values = [&core](const Program& program, uint32_t base) {
        const auto& per_core_args = GetRuntimeArgs(program, 0, core);
        const auto& common_args = GetCommonRuntimeArgs(program, 0);
        ASSERT_EQ(per_core_args.size(), 8u);
        ASSERT_EQ(common_args.size(), 8u);
        for (uint32_t i = 0; i < 8; ++i) {
            EXPECT_EQ(common_args[i], base + 1 + i) << "common merged slot " << i;
            EXPECT_EQ(per_core_args[i], base + 11 + i) << "per-core merged slot " << i;
        }
    };

    MockMesh mock;
    Program program{*mock.device, desc_v1};
    expect_values(program, 0);

    apply_descriptor_runtime_args(program, desc_v2);
    expect_values(program, 1000);
}

TEST(NamedArgsDescriptorCacheHit, CPU_PositionalRuntimeArgCountChangeIsRejected) {
    const CoreCoord core0{0, 0};
    const CoreCoord core1{1, 0};
    ProgramDescriptor desc{.kernels = {blaze_cache_hit_kernel(core0, core1, 0)}};
    ProgramDescriptor changed = desc;
    changed.kernels[0].runtime_args[0].second.push_back(99u);
    EXPECT_EQ(std::hash<ProgramDescriptor>{}(desc), std::hash<ProgramDescriptor>{}(changed))
        << "Per-core length is not part of the cache key";

    MockMesh mock;
    Program program{*mock.device, desc};
    const uint32_t core0_positional = GetRuntimeArgs(program, 0, core0)[0];
    const uint32_t core0_named = GetRuntimeArgs(program, 0, core0)[1];
    EXPECT_THROW(apply_descriptor_runtime_args(program, changed), std::runtime_error);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[0], core0_positional);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[1], core0_named);
}

TEST(NamedArgsDescriptorCacheHit, CPU_DroppedNamedOnlyCoreIsRejected) {
    const CoreCoord core0{0, 0};
    const CoreCoord core1{1, 0};
    auto make_kernel = [&](bool both_cores) {
        std::vector<std::pair<CoreCoord, uint32_t>> values = {{core0, 1u}};
        if (both_cores) {
            values.push_back({core1, 2u});
        }
        return KernelDescriptor{
            .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
            .core_ranges = CoreRangeSet(std::set<CoreRange>({CoreRange(core0, core1)})),
            .blaze_named_args = {.named_per_core_runtime_args = {{"my_kernel.core_idx", values}}},
            .config = DataMovementConfigDescriptor{},
        };
    };
    ProgramDescriptor desc{.kernels = {make_kernel(true)}};
    ProgramDescriptor dropped{.kernels = {make_kernel(false)}};
    EXPECT_EQ(std::hash<ProgramDescriptor>{}(desc), std::hash<ProgramDescriptor>{}(dropped))
        << "Named-arg schema hash does not include which cores carry values";

    MockMesh mock;
    Program program{*mock.device, desc};
    const uint32_t core1_before = GetRuntimeArgs(program, 0, core1)[0];
    EXPECT_THROW(apply_descriptor_runtime_args(program, dropped), std::runtime_error);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core1)[0], core1_before);
}

TEST(RuntimeArgCountCacheHit, CPU_PaddedDispatchCapacityIsNotTheLogicalCount) {
    const CoreCoord core0{0, 0};
    const CoreCoord core1{0, 1};
    ProgramDescriptor desc{
        .kernels = {KernelDescriptor{
            .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
            .core_ranges = CoreRangeSet(CoreRange(core0, core1)),
            .runtime_args = {{core0, {1u, 2u}}, {core1, {5u, 6u, 7u, 8u}}},
            .config = DataMovementConfigDescriptor{},
        }}};
    MockMesh mock;
    Program program{*mock.device, desc};
    auto kernel = program.impl().get_kernel(0);
    uint32_t max_stored = 0;
    for (const CoreCoord& core : {core0, core1}) {
        max_stored = std::max(max_stored, static_cast<uint32_t>(kernel->runtime_args(core).size()));
    }
    CoreRangeSet ranges = kernel->core_range_set();
    kernel->set_runtime_args_count(ranges, max_stored);
    ASSERT_EQ(GetRuntimeArgs(program, 0, core0).size(), 4u);
    ASSERT_EQ(GetRuntimeArgs(program, 0, core1).size(), 4u);

    ProgramDescriptor same_count = desc;
    same_count.kernels[0].runtime_args[0].second = {3u, 4u};
    same_count.kernels[0].runtime_args[1].second = {9u, 10u, 11u, 12u};
    apply_descriptor_runtime_args(program, same_count);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[0], 3u);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[1], 4u);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core1)[0], 9u);

    ProgramDescriptor grown = same_count;
    grown.kernels[0].runtime_args[0].second = {3u, 4u, 90u, 91u};
    EXPECT_THROW(apply_descriptor_runtime_args(program, grown), std::runtime_error);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[0], 3u);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[1], 4u);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core1)[0], 9u);
}

TEST(RuntimeArgCountCacheHit, CPU_DuplicateCoreEntryCannotExceedCachedCount) {
    // Two equal-length entries for one core are legal; growing only the first must still be rejected.
    const CoreCoord core0{0, 0};
    const CoreCoord core1{0, 1};
    const std::vector<uint32_t> core0_args{1u, 2u, 3u, 4u};
    const std::vector<uint32_t> core1_args{5u, 6u, 7u, 8u};
    ProgramDescriptor desc{
        .kernels = {KernelDescriptor{
            .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
            .core_ranges = CoreRangeSet(CoreRange(core0, core1)),
            .runtime_args = {{core0, core0_args}, {core0, core0_args}, {core1, core1_args}},
            .config = DataMovementConfigDescriptor{},
        }}};
    MockMesh mock;
    Program program{*mock.device, desc};
    ASSERT_EQ(GetRuntimeArgs(program, 0, core0).size(), 4u);
    ASSERT_EQ(GetRuntimeArgs(program, 0, core1).size(), 4u);

    ProgramDescriptor grown = desc;
    grown.kernels[0].runtime_args[0].second = {1u, 2u, 3u, 4u, 90u, 91u, 92u, 93u};
    EXPECT_EQ(std::hash<ProgramDescriptor>{}(desc), std::hash<ProgramDescriptor>{}(grown))
        << "A duplicate core entry keeps the entry count, so the default hash is unchanged";
    EXPECT_THROW(apply_descriptor_runtime_args(program, grown), std::runtime_error);
    for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[i], core0_args[i]);
        EXPECT_EQ(GetRuntimeArgs(program, 0, core1)[i], core1_args[i]);
    }

    ProgramDescriptor same_count = desc;
    same_count.kernels[0].runtime_args[0].second = {9u, 10u, 11u, 12u};
    same_count.kernels[0].runtime_args[1].second = {13u, 14u, 15u, 16u};
    same_count.kernels[0].runtime_args[2].second = {17u, 18u, 19u, 20u};
    apply_descriptor_runtime_args(program, same_count);
    for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[i], same_count.kernels[0].runtime_args[1].second[i]);
        EXPECT_EQ(GetRuntimeArgs(program, 0, core1)[i], same_count.kernels[0].runtime_args[2].second[i]);
    }
}

TEST(RuntimeArgCountCacheHit, CPU_TrailingEmptyDuplicateReusesCachedCount) {
    // SetRuntimeArgs skips an empty list, so a trailing empty duplicate keeps the earlier count.
    const CoreCoord core0{0, 0};
    const CoreCoord core1{0, 1};
    const std::vector<uint32_t> core0_args{1u, 2u};
    const std::vector<uint32_t> core1_args{5u, 6u, 7u, 8u};
    ProgramDescriptor desc{
        .kernels = {KernelDescriptor{
            .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
            .core_ranges = CoreRangeSet(CoreRange(core0, core1)),
            .runtime_args = {{core0, core0_args}, {core0, {}}, {core1, core1_args}},
            .config = DataMovementConfigDescriptor{},
        }}};
    MockMesh mock;
    Program program{*mock.device, desc};
    ASSERT_EQ(GetRuntimeArgs(program, 0, core0).size(), core0_args.size());
    ASSERT_EQ(GetRuntimeArgs(program, 0, core1).size(), core1_args.size());

    apply_descriptor_runtime_args(program, desc);
    for (uint32_t i = 0; i < core0_args.size(); ++i) {
        EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[i], core0_args[i]);
    }

    ProgramDescriptor same_count = desc;
    same_count.kernels[0].runtime_args[0].second = {9u, 10u};
    apply_descriptor_runtime_args(program, same_count);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[0], 9u);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[1], 10u);

    ProgramDescriptor grown = same_count;
    grown.kernels[0].runtime_args[0].second = {9u, 10u, 11u};
    EXPECT_THROW(apply_descriptor_runtime_args(program, grown), std::runtime_error);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[0], 9u);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[1], 10u);

    ProgramDescriptor emptied = desc;
    emptied.kernels[0].runtime_args = {{core0, {}}, {core1, core1_args}};
    EXPECT_THROW(apply_descriptor_runtime_args(program, emptied), std::runtime_error);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core0)[0], 9u);
}

TEST(RuntimeArgCountCacheHit, CPU_OmittedCoreIsRejected) {
    const CoreCoord core0{0, 0};
    const CoreCoord core1{0, 1};
    ProgramDescriptor desc{
        .kernels = {KernelDescriptor{
            .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
            .core_ranges = CoreRangeSet(CoreRange(core0, core1)),
            .runtime_args = {{core0, {1u, 2u, 3u, 4u}}, {core1, {5u, 6u, 7u, 8u}}},
            .config = DataMovementConfigDescriptor{},
        }}};
    MockMesh mock;
    Program program{*mock.device, desc};
    const uint32_t core1_before = GetRuntimeArgs(program, 0, core1)[0];

    ProgramDescriptor missing = desc;
    missing.kernels[0].runtime_args = {{core0, {1u, 2u, 3u, 4u}}};
    EXPECT_THROW(apply_descriptor_runtime_args(program, missing), std::runtime_error);
    EXPECT_EQ(GetRuntimeArgs(program, 0, core1)[0], core1_before);
}

TEST(RuntimeArgCountCacheHit, CPU_EmptyCommonArgsSurviveCountFinalization) {
    const CoreCoord core{0, 0};
    ProgramDescriptor desc{
        .kernels = {KernelDescriptor{
            .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
            .core_ranges = CoreRangeSet(CoreRange(core, core)),
            .runtime_args = {{core, {1u, 2u, 3u, 4u}}},
            .config = DataMovementConfigDescriptor{},
        }}};
    MockMesh mock;
    Program program{*mock.device, desc};
    auto kernel = program.impl().get_kernel(0);
    kernel->set_common_runtime_args_count(static_cast<uint32_t>(kernel->common_runtime_args().size()));
    apply_descriptor_runtime_args(program, desc);

    ProgramDescriptor nonempty = desc;
    nonempty.kernels[0].common_runtime_args = {1u};
    EXPECT_THROW(apply_descriptor_runtime_args(program, nonempty), std::runtime_error);

    ProgramDescriptor with_common = desc;
    with_common.kernels[0].common_runtime_args = {10u, 11u};
    Program populated{*mock.device, with_common};
    ProgramDescriptor cleared = with_common;
    cleared.kernels[0].common_runtime_args.clear();
    const uint32_t common_before = GetCommonRuntimeArgs(populated, 0)[0];
    EXPECT_THROW(apply_descriptor_runtime_args(populated, cleared), std::runtime_error);
    EXPECT_EQ(GetCommonRuntimeArgs(populated, 0)[0], common_before);
}

// ============================================================================
// Kernels built from the same named args share one namespace map (process_named_args builds each distinct map once).
// The shared map must be the one each kernel would build, so the generated header and the kernel hash are unchanged.
// ============================================================================

namespace {

ProgramDescriptor blaze_shared_namespaces_program(uint32_t base, uint32_t ct_value) {
    KernelDescriptor kernel = blaze_cache_hit_kernel(CoreCoord{0, 0}, CoreCoord{1, 0}, base);
    kernel.named_compile_time_args = {{"legacy.param", 7}};
    kernel.blaze_named_args.named_compile_time_args = {{"my_kernel.param", ct_value}, {"top_level", 3}};
    return ProgramDescriptor{.kernels = {kernel}};
}

void blaze_expect_runtime_namespaces(const NamedRuntimeArgNamespaces& namespaces) {
    ASSERT_EQ(namespaces.size(), 1u);
    const auto& entries = namespaces.at("my_kernel");
    // Common slots follow the one positional common arg, per-core slots the one positional per-core arg.
    const std::vector<std::tuple<std::string, uint32_t, uint32_t, RuntimeArgDispatch>> expected = {
        {"marker", 1, 1, RuntimeArgDispatch::COMMON},
        {"data", 2, 2, RuntimeArgDispatch::COMMON},
        {"core_idx", 1, 1, RuntimeArgDispatch::PER_CORE},
        {"weights", 2, 2, RuntimeArgDispatch::PER_CORE},
    };
    ASSERT_EQ(entries.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(std::tie(entries[i].field, entries[i].index, entries[i].length, entries[i].dispatch), expected[i])
            << "entry " << i;
    }
}

std::string blaze_construction_error(
    const std::shared_ptr<distributed::MeshDevice>& device, const ProgramDescriptor& desc) {
    try {
        Program program{*device, desc};
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

}  // namespace

TEST(NamedArgsSharedNamespaces, CPU_SameNamedArgsShareTheMapEachWouldBuild) {
    MockMesh mock;
    Program first{*mock.device, blaze_shared_namespaces_program(0, 5)};
    // Other runtime values, same names: the same maps.
    Program same{*mock.device, blaze_shared_namespaces_program(1000, 5)};
    // One compile-time value differs: its own CT map, the same RT map.
    Program other{*mock.device, blaze_shared_namespaces_program(0, 6)};
    const auto first_kernel = first.impl().get_kernel(0);
    const auto same_kernel = same.impl().get_kernel(0);
    const auto other_kernel = other.impl().get_kernel(0);

    EXPECT_EQ(&first_kernel->named_ct_arg_namespaces(), &same_kernel->named_ct_arg_namespaces());
    EXPECT_EQ(&first_kernel->named_runtime_arg_namespaces(), &same_kernel->named_runtime_arg_namespaces());
    EXPECT_NE(&first_kernel->named_ct_arg_namespaces(), &other_kernel->named_ct_arg_namespaces());
    EXPECT_EQ(&first_kernel->named_runtime_arg_namespaces(), &other_kernel->named_runtime_arg_namespaces());

    const NamedCTArgNamespaces expected_first = {
        {"", {{"top_level", 3}}}, {"legacy", {{"param", 7}}}, {"my_kernel", {{"param", 5}}}};
    const NamedCTArgNamespaces expected_other = {
        {"", {{"top_level", 3}}}, {"legacy", {{"param", 7}}}, {"my_kernel", {{"param", 6}}}};
    EXPECT_EQ(first_kernel->named_ct_arg_namespaces(), expected_first);
    EXPECT_EQ(other_kernel->named_ct_arg_namespaces(), expected_other);
    blaze_expect_runtime_namespaces(first_kernel->named_runtime_arg_namespaces());

    EXPECT_EQ(first_kernel->compute_hash(), same_kernel->compute_hash());
    EXPECT_NE(first_kernel->compute_hash(), other_kernel->compute_hash());
    // Runtime values still land per program.
    blaze_expect_cache_hit_values(first, CoreCoord{0, 0}, CoreCoord{1, 0}, 0);
    blaze_expect_cache_hit_values(same, CoreCoord{0, 0}, CoreCoord{1, 0}, 1000);
}

TEST(NamedArgsSharedNamespaces, CPU_RuntimeSlotsFollowThePositionalCounts) {
    // Same names, one more positional common arg: the named common slots move, so the RT map is not shared.
    MockMesh mock;
    ProgramDescriptor shifted = blaze_shared_namespaces_program(0, 5);
    shifted.kernels[0].common_runtime_args.push_back(99);
    Program first{*mock.device, blaze_shared_namespaces_program(0, 5)};
    Program moved{*mock.device, shifted};
    const auto& moved_entries = moved.impl().get_kernel(0)->named_runtime_arg_namespaces().at("my_kernel");
    EXPECT_NE(
        &first.impl().get_kernel(0)->named_runtime_arg_namespaces(),
        &moved.impl().get_kernel(0)->named_runtime_arg_namespaces());
    ASSERT_EQ(moved_entries.size(), 4u);
    EXPECT_EQ(moved_entries[0].index, 2u) << "marker follows two positional common args";
    EXPECT_EQ(moved_entries[1].index, 3u) << "data follows marker";
    EXPECT_EQ(moved_entries[2].index, 1u) << "per-core slots are unchanged";
}

TEST(NamedArgsSharedNamespaces, CPU_InvalidNamedArgsFailEveryTime) {
    // An input that fails validation is never recorded: it fails again, and a valid input like it does not mask it.
    MockMesh mock;
    ProgramDescriptor duplicate = blaze_shared_namespaces_program(0, 5);
    duplicate.kernels[0].blaze_named_args.named_compile_time_args.push_back({"my_kernel.param", 5});
    ProgramDescriptor bad_rt_name = blaze_shared_namespaces_program(0, 5);
    bad_rt_name.kernels[0].blaze_named_args.named_common_runtime_args[0].name = "my_kernel.bad-name";
    // Keeps the valid input's maps live across the invalid attempts.
    Program valid{*mock.device, blaze_shared_namespaces_program(0, 5)};

    for (int attempt = 0; attempt < 2; ++attempt) {
        EXPECT_NE(
            blaze_construction_error(mock.device, duplicate).find("duplicate name 'my_kernel.param'"),
            std::string::npos)
            << "attempt " << attempt;
        EXPECT_NE(
            blaze_construction_error(mock.device, bad_rt_name).find("'bad-name' is not a valid"), std::string::npos)
            << "attempt " << attempt;
        EXPECT_EQ(blaze_construction_error(mock.device, blaze_shared_namespaces_program(0, 5)), "")
            << "attempt " << attempt;
    }
}

TEST(NamedArgsSharedNamespaces, CPU_EachContextBuildsItsOwnMaps) {
    // Two live contexts each build their own maps. A context created after one is torn down (it may reuse the
    // context id) does not find the old context's maps either, even while a kernel from it still holds them.
    std::shared_ptr<Kernel> torn_down_kernel;
    {
        MockMesh first;
        MockMesh second;
        Program in_first{*first.device, blaze_shared_namespaces_program(0, 5)};
        Program in_second{*second.device, blaze_shared_namespaces_program(0, 5)};
        ASSERT_NE(in_first.impl().get_context_id().get(), in_second.impl().get_context_id().get());
        const auto first_kernel = in_first.impl().get_kernel(0);
        const auto second_kernel = in_second.impl().get_kernel(0);
        EXPECT_NE(&first_kernel->named_ct_arg_namespaces(), &second_kernel->named_ct_arg_namespaces());
        EXPECT_NE(&first_kernel->named_runtime_arg_namespaces(), &second_kernel->named_runtime_arg_namespaces());
        EXPECT_EQ(first_kernel->named_ct_arg_namespaces(), second_kernel->named_ct_arg_namespaces());
        blaze_expect_runtime_namespaces(second_kernel->named_runtime_arg_namespaces());
        torn_down_kernel = first_kernel;
    }
    MockMesh later;
    Program in_later{*later.device, blaze_shared_namespaces_program(0, 5)};
    const auto later_kernel = in_later.impl().get_kernel(0);
    EXPECT_NE(&torn_down_kernel->named_ct_arg_namespaces(), &later_kernel->named_ct_arg_namespaces());
    EXPECT_NE(&torn_down_kernel->named_runtime_arg_namespaces(), &later_kernel->named_runtime_arg_namespaces());
    EXPECT_EQ(torn_down_kernel->named_ct_arg_namespaces(), later_kernel->named_ct_arg_namespaces());
    blaze_expect_runtime_namespaces(later_kernel->named_runtime_arg_namespaces());
}

namespace {

// Runs `lookup` on two threads over one fresh cache. Each build waits until the other thread has built too, so both
// lookups miss and both build before either publishes.
template <typename Lookup>
auto blaze_concurrent_misses(Lookup lookup) {
    std::mutex mutex;
    std::condition_variable cv;
    int built = 0;
    experimental::blaze::NamedArgNamespaceCache cache([&] {
        std::unique_lock lock(mutex);
        ++built;
        cv.notify_all();
        EXPECT_TRUE(cv.wait_for(lock, std::chrono::seconds(30), [&] { return built == 2; }))
            << "the other lookup did not build";
    });
    decltype(lookup(cache)) results[2];
    std::thread other([&] { results[1] = lookup(cache); });
    results[0] = lookup(cache);
    other.join();
    return std::pair(results[0], results[1]);
}

}  // namespace

TEST(NamedArgsSharedNamespaces, CPU_ConcurrentMissesReturnTheFirstPublishedMap) {
    const KernelDescriptor kernel = blaze_shared_namespaces_program(0, 5).kernels[0];

    const auto [ct_first, ct_second] =
        blaze_concurrent_misses([&](auto& cache) { return cache.ct_arg_namespaces(kernel); });
    ASSERT_NE(ct_first, nullptr);
    EXPECT_EQ(ct_first.get(), ct_second.get()) << "the second to publish must return the first one's map";
    const NamedCTArgNamespaces expected_ct = {
        {"", {{"top_level", 3}}}, {"legacy", {{"param", 7}}}, {"my_kernel", {{"param", 5}}}};
    EXPECT_EQ(*ct_first, expected_ct);

    const auto [rt_first, rt_second] =
        blaze_concurrent_misses([&](auto& cache) { return cache.runtime_arg_namespaces(kernel); });
    ASSERT_NE(rt_first, nullptr);
    EXPECT_EQ(rt_first.get(), rt_second.get()) << "the second to publish must return the first one's map";
    blaze_expect_runtime_namespaces(*rt_first);
}
