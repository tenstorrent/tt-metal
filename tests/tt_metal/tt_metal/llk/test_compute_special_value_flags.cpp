// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "llk_device_fixture.hpp"
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "tt_metal/impl/program/program_impl.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "tests/tt_metal/tt_metal/test_kernels/compute/compute_special_value_flags.h"

namespace tt::tt_metal {
namespace {

// Outside the valid flag range, with all flag bits clear so a masked check cannot pass on unwritten data.
constexpr uint32_t kUnwrittenFlags = 0xDEAD0000;

// With no snapshots the kernel runs SFPU arithmetic. Otherwise it decodes the supplied snapshots,
// replacing the first with a register read if a nonzero test pattern was supplied.
void run_flags_kernel(
    distributed::MeshDevice& device, std::vector<uint32_t>& result, uint32_t test_pattern, uint32_t num_snapshots) {
    constexpr CoreCoord core = {0, 0};
    const auto num_results = result.size();
    const uint32_t result_bytes = num_results * sizeof(uint32_t);
    const NodeCoord node(core.x, core.y);
    const KernelSpecName compute{"compute"};

    const KernelSpec compute_spec{
        .unique_id = compute,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/compute_special_value_flags.cpp",
        .num_threads = 1,
        .runtime_arg_schema = {.runtime_arg_names = {"result_l1_addr", "test_pattern", "num_snapshots"}},
        .hw_config = ComputeHardwareConfig{},
    };

    const WorkUnitSpec work_unit{
        .name = "main",
        .kernels = {compute},
        .target_nodes = node,
    };

    const ProgramSpec spec{
        .name = "compute_special_value_flags",
        .kernels = {compute_spec},
        .work_units = {work_unit},
    };

    Program program(device, spec);

    auto result_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = result_bytes},
        {.page_size = result_bytes, .buffer_type = BufferType::L1},
        &device);

    const uint32_t bank_id = device.allocator()->get_bank_ids_from_logical_core(BufferType::L1, core).at(0);

    const uint32_t result_l1_addr =
        result_buffer->address() + device.allocator()->get_bank_offset(BufferType::L1, bank_id);

    ASSERT_TRUE(slow_dispatch::WriteToL1(device, core, result_l1_addr, result));

    ProgramRunArgs params;

    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = compute,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {
                    {"result_l1_addr", result_l1_addr},
                    {"test_pattern", test_pattern},
                    {"num_snapshots", num_snapshots},
                }),
        },
    };

    program.set_program_run_args(params);

    LaunchProgram(device, std::move(program));

    ASSERT_TRUE(slow_dispatch::ReadFromL1(device, core, result_l1_addr, result_bytes, result));
    ASSERT_EQ(result.size(), num_results);
}

}  // namespace

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, ComputeSpecialValueFlags) {
    using namespace special_value_flags;
    // Distinct packer, FPU and SFPU fields, including the software-writable bit 7.
    constexpr uint32_t test_pattern = 0xFACE;
    std::vector<uint32_t> result(snapshot_offset(1), kUnwrittenFlags);
    ASSERT_NO_FATAL_FAILURE(run_flags_kernel(device(), result, test_pattern, 1));
    EXPECT_EQ(result[InitialClear], 0u) << "Initial clear failed";
    EXPECT_EQ(result[FirstRead], test_pattern) << "Incorrect register read";
    EXPECT_EQ(result[SecondRead], test_pattern) << "Reading modified the sticky flags";
    EXPECT_EQ(result[FinalClear], 0u) << "Final clear failed";

    constexpr uint32_t offset = snapshot_offset(0);
    EXPECT_EQ(result[offset + Raw], test_pattern);
    EXPECT_EQ(result[offset + Fpu], 0xCu);
    EXPECT_EQ(result[offset + Sfpu], 0xEu);
    EXPECT_EQ(result[offset + Packer], 0xFAu);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, ComputeSpecialValueFlagsExtraction) {
    using namespace special_value_flags;
    struct Snapshot {
        uint32_t raw;
        uint32_t fpu;
        uint32_t sfpu;
        uint32_t packer;
    };
    constexpr std::array snapshots{
        Snapshot{0x0000, 0x0, 0x0, 0x00},
        Snapshot{0x0070, 0x7, 0x0, 0x00},
        Snapshot{0x000F, 0x0, 0xF, 0x00},
        Snapshot{0xFF00, 0x0, 0x0, 0xFF},
        Snapshot{0x0080, 0x8, 0x0, 0x00},
        Snapshot{0xFACE, 0xC, 0xE, 0xFA},
        Snapshot{0xFFFF, 0xF, 0xF, 0xFF},
        Snapshot{0xFFFF0000, 0x0, 0x0, 0x00},
    };
    std::vector<uint32_t> result(snapshot_offset(snapshots.size()), kUnwrittenFlags);
    for (uint32_t i = 0; i < snapshots.size(); ++i) {
        result[snapshot_offset(i) + Raw] = snapshots[i].raw;
    }
    ASSERT_NO_FATAL_FAILURE(run_flags_kernel(device(), result, /*test_pattern=*/0, snapshots.size()));

    for (uint32_t i = 0; i < snapshots.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "Snapshot " << snapshots[i].raw);
        const uint32_t offset = snapshot_offset(i);
        EXPECT_EQ(result[offset + Raw], snapshots[i].raw);
        EXPECT_EQ(result[offset + Fpu], snapshots[i].fpu);
        EXPECT_EQ(result[offset + Sfpu], snapshots[i].sfpu);
        EXPECT_EQ(result[offset + Packer], snapshots[i].packer);
    }
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, ComputeSpecialValueFlagsSfpu) {
    using namespace special_value_flags;
    constexpr uint32_t sfpu_infinity = 1u << 2;
    std::vector<uint32_t> result(ArithmeticWords, kUnwrittenFlags);
    ASSERT_NO_FATAL_FAILURE(run_flags_kernel(device(), result, /*test_pattern=*/0, /*num_snapshots=*/0));
    EXPECT_EQ(result[FiniteControl], 0u) << "1 * 1 raised a flag";
    EXPECT_EQ(result[InfinityProduct] & sfpu_infinity, sfpu_infinity)
        << "+Inf * 1 did not raise the SFPU infinity flag";
    EXPECT_EQ(result[FiniteProduct], result[InfinityProduct]) << "1 * 1 changed the sticky SFPU flags";
    EXPECT_EQ(result[AfterClear], 0u) << "Clear did not reset arithmetic flags";
}

}  // namespace tt::tt_metal
