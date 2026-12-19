// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include "common/mesh_dispatch_fixture.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

using NocInlineWriteFixture = MeshDispatchFixture;

// Inline writes of 4 bytes at offsets 0, 4 and 16 of a NoC word must land the value and touch no other byte.
// Quasar's NIU takes an inline write's data from INLINE_DATA and reads AT_LEN as a byte count, so programming it
// the Wormhole/Blackhole way (value in AT_DATA, byte-enable mask in AT_LEN) writes the wrong bytes. NOC API v1
// programs the NIU directly; run with TT_METAL_QUASAR_NOC_API_VERSION=1 to cover it.
TEST_F(NocInlineWriteFixture, TensixInlineWriteLandsOnlyFourBytes) {
    if (arch_ != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar NOC API inline-write test";
    }
    constexpr NodeCoord core = {0, 0};
    constexpr uint32_t noc_word_bytes = 256;
    constexpr uint32_t num_words = 2 * noc_word_bytes / sizeof(uint32_t);
    constexpr uint32_t fill = 0xEEEEEEEE;
    constexpr uint32_t value = 0x11223344;

    const auto& mesh_device = devices_[0];
    const uint32_t l1_base = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t buf_addr = (l1_base + noc_word_bytes - 1) & ~(noc_word_bytes - 1);
    std::vector<uint32_t> init(num_words, fill);
    slow_dispatch::WriteToL1(*mesh_device, core, buf_addr, init);

    const KernelSpecName kernel_name{"inline_writer"};
    KernelSpec kernel_spec{
        .unique_id = kernel_name,
        .source = std::string("tests/tt_metal/tt_metal/test_kernels/dataflow/noc_inline_write_probe.cpp"),
        .num_threads = 1,
        .runtime_arg_schema = {.runtime_arg_names = {"buf_addr", "value"}},
        .hw_config = DataMovementHardwareConfig{},
    };
    WorkUnitSpec work_unit{.name = "main", .kernels = {kernel_name}, .target_nodes = core};
    ProgramSpec spec{.name = "noc_inline_write", .kernels = {kernel_spec}, .work_units = {work_unit}};
    Program program(*mesh_device, spec);
    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
        .kernel = kernel_name,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(core, {{"buf_addr", buf_addr}, {"value", value}}),
    });
    program.set_program_run_args(run_args);

    distributed::MeshWorkload workload;
    distributed::MeshCoordinate zero_coord{0, 0};
    workload.add_program(distributed::MeshCoordinateRange{zero_coord, zero_coord}, std::move(program));
    RunProgram(mesh_device, workload);

    std::vector<uint32_t> expected(num_words, fill);
    expected[0] = value;
    expected[1] = value + 1;
    expected[4] = value + 2;
    std::vector<uint32_t> readback;
    slow_dispatch::ReadFromL1(*mesh_device, core, buf_addr, num_words * sizeof(uint32_t), readback);
    ASSERT_EQ(readback.size(), expected.size());
    for (uint32_t i = 0; i < num_words; i++) {
        EXPECT_EQ(readback[i], expected[i]) << "word " << i << " (byte offset " << i * sizeof(uint32_t) << ")";
    }
}

}  // namespace tt::tt_metal
