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

namespace tt::tt_metal {

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, ComputeSpecialValueFlags) {
    constexpr CoreCoord core = {0, 0};
    // Distinct packer, FPU and SFPU fields, including the software-writable bit 7.
    constexpr uint32_t test_pattern = 0xFACE;
    struct Snapshot {
        uint32_t raw;
        uint32_t fpu;
        uint32_t sfpu;
        uint32_t packer;
    };
    constexpr std::array snapshots{
        Snapshot{test_pattern, 0xC, 0xE, 0xFA},
        Snapshot{0x0000, 0x0, 0x0, 0x00},
        Snapshot{0x0070, 0x7, 0x0, 0x00},
        Snapshot{0x000F, 0x0, 0xF, 0x00},
        Snapshot{0xFF00, 0x0, 0x0, 0xFF},
        Snapshot{0x0080, 0x8, 0x0, 0x00},
        Snapshot{0xFFFF, 0xF, 0xF, 0xFF},
        Snapshot{0xFFFF0000, 0x0, 0x0, 0x00},
    };
    // Four register results followed by (raw, FPU, SFPU, packer) for each snapshot.
    constexpr uint32_t num_results = 4 + 4 * snapshots.size();
    constexpr uint32_t result_bytes = num_results * sizeof(uint32_t);

    auto& device = this->device();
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

    std::vector<uint32_t> result(num_results, 0xDEADBEEF);
    // The kernel supplies the first snapshot from the hardware register.
    for (uint32_t i = 1; i < snapshots.size(); ++i) {
        result[4 + 4 * i] = snapshots[i].raw;
    }
    slow_dispatch::WriteToL1(device, core, result_l1_addr, result);

    ProgramRunArgs params;

    // Pass runtime args to the kernel
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = compute,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {
                    {"result_l1_addr", result_l1_addr},
                    {"test_pattern", test_pattern},
                    {"num_snapshots", static_cast<uint32_t>(snapshots.size())},
                }),
        },
    };

    program.set_program_run_args(params);

    LaunchProgram(device, std::move(program));

    slow_dispatch::ReadFromL1(device, core, result_l1_addr, result_bytes, result);

    ASSERT_EQ(result.size(), num_results);

    EXPECT_EQ(result[0], 0u) << "Initial clear failed";
    EXPECT_EQ(result[1], test_pattern) << "Incorrect register read";
    EXPECT_EQ(result[2], test_pattern) << "Reading modified the sticky flags";
    EXPECT_EQ(result[3], 0u) << "Final clear failed";

    for (uint32_t i = 0; i < snapshots.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "Snapshot " << snapshots[i].raw);
        const uint32_t offset = 4 + 4 * i;
        EXPECT_EQ(result[offset], snapshots[i].raw);
        EXPECT_EQ(result[offset + 1], snapshots[i].fpu);
        EXPECT_EQ(result[offset + 2], snapshots[i].sfpu);
        EXPECT_EQ(result[offset + 3], snapshots[i].packer);
    }
}

}  // namespace tt::tt_metal
