// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/tilize_utils.hpp>
#include <cstdint>

#include "dfb_test_common.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

namespace {

constexpr std::uint32_t element_bytes = sizeof(std::uint16_t);
constexpr std::uint32_t rows = 64;
constexpr std::uint32_t cols = 64;
constexpr std::uint32_t total_elements = rows * cols;
constexpr std::uint32_t total_bytes = total_elements * element_bytes;

std::vector<std::uint16_t> row_major_pattern() {
    // Each element holds its row-major index, so a mismatch shows which (row, col) landed where.
    std::vector<std::uint16_t> data(total_elements);
    for (std::uint32_t i = 0; i < total_elements; ++i) {
        data[i] = static_cast<std::uint16_t>(i);
    }
    return data;
}

std::vector<std::uint16_t> run_layout_kernel(
    distributed::MeshDevice& device, const std::string& kernel_path, const std::vector<std::uint16_t>& input) {
    const CoreCoord node{0, 0};

    distributed::DeviceLocalBufferConfig local_config{.page_size = total_bytes, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig buffer_config{.size = total_bytes};
    auto in_buffer = distributed::MeshBuffer::create(buffer_config, local_config, &device);
    auto out_buffer = distributed::MeshBuffer::create(buffer_config, local_config, &device);

    const m2::KernelSpecName LAYOUT{"layout"};
    auto layout = make_dm_kernel(LAYOUT, kernel_path, 1);
    layout.compile_time_args = {
        {"in_addr", static_cast<std::uint32_t>(in_buffer->address())},
        {"out_addr", static_cast<std::uint32_t>(out_buffer->address())},
        {"rows", rows},
        {"cols", cols},
        {"element_bytes", element_bytes},
    };

    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {LAYOUT},
        .target_nodes = m2::NodeCoord{0, 0},
    };
    m2::ProgramSpec spec{
        .name = "exp6_idma_layout",
        .kernels = {layout},
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(device, spec);

    m2::ProgramRunArgs params;
    params.kernel_run_args = {m2::ProgramRunArgs::KernelRunArgs{.kernel = LAYOUT}};
    m2::SetProgramRunArgs(program, params);

    slow_dispatch::WriteToL1(
        device,
        node,
        in_buffer->address(),
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(input.data()), total_bytes));
    // L1 keeps data across runs on emu/silicon; a sentinel stops a stale correct result from passing.
    const std::vector<std::uint16_t> cleared(total_elements, 0xFFFF);
    slow_dispatch::WriteToL1(
        device,
        node,
        out_buffer->address(),
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(cleared.data()), total_bytes));
    LaunchProgram(device, std::move(program));

    std::vector<std::uint16_t> output(total_elements);
    slow_dispatch::ReadFromL1(
        device,
        node,
        out_buffer->address(),
        std::span<std::uint8_t>(reinterpret_cast<std::uint8_t*>(output.data()), total_bytes));
    return output;
}

}  // namespace

TEST_F(UnitMeshFixture, Experiment6_IdmaTilize) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    const std::vector<std::uint16_t> input = row_major_pattern();
    const std::vector<std::uint16_t> golden = tilize_nfaces(input, rows, cols);
    const std::vector<std::uint16_t> output = run_layout_kernel(
        this->device(), "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_6_idma_tilize.cpp", input);
    EXPECT_EQ(golden, output);
}

TEST_F(UnitMeshFixture, Experiment6_IdmaUntilize) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    const std::vector<std::uint16_t> golden = row_major_pattern();
    const std::vector<std::uint16_t> input = tilize_nfaces(golden, rows, cols);
    const std::vector<std::uint16_t> output = run_layout_kernel(
        this->device(), "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_6_idma_untilize.cpp", input);
    EXPECT_EQ(golden, output);
}

}  // namespace tt::tt_metal
