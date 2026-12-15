// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <cstddef>
#include <cstdint>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "gtest/gtest.h"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/stimulus.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>

using namespace tt::test_utils;
using namespace tt::tt_metal;

namespace tt::test::buffer::detail {
bool SimpleL1Loopback(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, size_t local_address, size_t byte_size) {
    std::vector<uint8_t> inputs = generate_uniform_random_vector<uint8_t>(0, UINT8_MAX, byte_size);
    std::vector<uint8_t> outputs(byte_size);
    CoreCoord bank0_logical_core = mesh_device->allocator()->get_logical_core_from_bank_id(0);
    slow_dispatch::WriteToL1(*mesh_device, bank0_logical_core, local_address, inputs);
    slow_dispatch::ReadFromL1(*mesh_device, bank0_logical_core, local_address, outputs);
    bool pass = (inputs == outputs);
    if (not pass) {
        log_info(tt::LogTest, "Mismatch at Core={}, Packet Size(in Bytes)={}", bank0_logical_core.str(), byte_size);
    }
    return pass;
}
// input_l1_buffer -->  Reader reads from this location --> CB --> Writer --> output_l1_buffer
bool SimpleTiledL1WriteCBRead(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    CoreCoord core,
    size_t input_local_address,
    size_t output_local_address,
    size_t byte_size) {
    TT_FATAL(
        (byte_size % (32 * 32 * 2)) == 0,
        "byte_size={} must be multiple of tile size (32x32x2(w*h*datum_byte_size))",
        byte_size);
    int page_size = (32 * 32 * 2);
    int num_tiles = byte_size / page_size;

    std::vector<uint32_t> inputs = generate_uniform_random_vector<uint32_t>(5, 5, byte_size / sizeof(uint32_t));
    std::vector<uint32_t> outputs;

    auto& cq = mesh_device->mesh_command_queue(0);
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    const CoreCoord phys_core = mesh_device->worker_core_from_logical_core(core);

    // L1 DFB (one entry per tile) between the reader and the writer; the reader/writer interface with L1 banks.
    const DFBSpecName L1_DFB{"l1_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};

    DataflowBufferSpec l1_dfb_spec{
        .unique_id = L1_DFB,
        .entry_size = static_cast<uint32_t>(page_size),
        .num_entries = static_cast<uint32_t>(num_tiles),
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    uint32_t bank_id = mesh_device->allocator()->get_bank_ids_from_logical_core(tt_metal::BufferType::L1, core)[0];
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary_2_0_named_args.cpp",
        .compiler_options = {.defines = {{"INTERFACE_WITH_L1", "1"}}},
        .dfb_bindings = {ProducerOf(L1_DFB, "out")},
        .runtime_arg_schema = {.runtime_arg_names = {"src_addr", "src_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = tt_metal::NOC::NOC_0}},
    };
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0_named_args.cpp",
        .compiler_options = {.defines = {{"INTERFACE_WITH_L1", "1"}}},
        .dfb_bindings = {ConsumerOf(L1_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::NOC_1}},
    };
    WorkUnitSpec work_unit{
        .name = "main",
        .kernels = {READER, WRITER},
        .target_nodes = core,
    };
    ProgramSpec spec{
        .name = "simple_l1_read_write",
        .kernels = {reader_spec, writer_spec},
        .dataflow_buffers = {l1_dfb_spec},
        .work_units = {work_unit},
    };
    Program program = Program(*mesh_device, spec);

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                core,
                {{"src_addr", static_cast<uint32_t>(input_local_address)},
                 {"src_bank_id", bank_id},
                 {"num_tiles", static_cast<uint32_t>(num_tiles)},
                 {"dram_page_stride", static_cast<uint32_t>(page_size)}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                core,
                {{"dst_addr", static_cast<uint32_t>(output_local_address)},
                 {"dst_bank_id", bank_id},
                 {"num_tiles", static_cast<uint32_t>(num_tiles)},
                 {"dram_page_stride", static_cast<uint32_t>(page_size)}}),
        },
    };
    program.set_program_run_args(run_args);
    workload.add_program(device_range, std::move(program));

    slow_dispatch::WriteToL1(*mesh_device, core, input_local_address, inputs);
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);
    slow_dispatch::ReadFromL1(*mesh_device, core, input_local_address, byte_size, outputs);
    log_debug(tt::LogTest, "input readback inputs[0]={} == readback[0]={}", inputs[0], outputs[0]);
    slow_dispatch::ReadFromL1(*mesh_device, core, output_local_address, byte_size, outputs);
    log_debug(tt::LogTest, "inputs[0]={} == outputs[0]={}", inputs[0], outputs[0]);
    bool pass = (inputs == outputs);
    if (not pass) {
        log_info(
            tt::LogTest,
            "Mismatch at Core={}, phys_core={}, Packet Size(in Bytes)={}",
            core.str(),
            phys_core.str(),
            byte_size);
    }
    return pass;
}

}  // namespace tt::test::buffer::detail

using namespace tt::test::buffer::detail;

namespace tt::tt_metal {

TEST_F(MeshDeviceFixture, TestSimpleL1BufferLo) {
    for (auto& device : this->devices_) {
        size_t lo_address =
            device->l1_size_per_core() - device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1);
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 1));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 2));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 4));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 8));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 16));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 32));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 1024));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 16 * 1024));
    }
}
TEST_F(MeshDeviceFixture, TestSimpleL1BufferHi) {
    for (auto& device : this->devices_) {
        size_t hi_address = device->l1_size_per_core() - (16 * 1024);
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 1));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 2));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 4));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 8));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 16));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 32));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 1024));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 16 * 1024));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSimpleL1ReadWriteTileLo) {
    for (auto& device : this->devices_) {
        size_t lo_address = 768 * 1024;
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {0, 0}, lo_address + 8 * 1024, lo_address + 16 * 1024, 2 * 1024));
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {0, 0}, lo_address + 8 * 1024, lo_address + 16 * 1024, 4 * 1024));
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {0, 0}, lo_address + 8 * 1024, lo_address + 16 * 1024, 6 * 1024));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSimpleL1ReadWriteTileHi) {
    for (auto& device : this->devices_) {
        size_t hi_address = device->l1_size_per_core() - (24 * 1024);
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {0, 0}, hi_address + 8 * 1024, hi_address + 16 * 1024, 2 * 1024));
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {0, 0}, hi_address + 8 * 1024, hi_address + 16 * 1024, 4 * 1024));
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {0, 0}, hi_address + 8 * 1024, hi_address + 16 * 1024, 6 * 1024));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSimpleL1ReadWritex2y2TileLo) {
    for (auto& device : this->devices_) {
        const CoreCoord grid = device->compute_with_storage_grid_size();
        if (grid.x < 3 || grid.y < 3) {
            GTEST_SKIP() << "Needs a compute grid of at least 3x3 (the test targets core {2, 2}); this device has "
                         << grid.x << "x" << grid.y << ".";
        }
        size_t lo_address = 768 * 1024;
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {2, 2}, lo_address + 8 * 1024, lo_address + 16 * 1024, 2 * 1024));
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {2, 2}, lo_address + 8 * 1024, lo_address + 16 * 1024, 4 * 1024));
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {2, 2}, lo_address + 8 * 1024, lo_address + 16 * 1024, 6 * 1024));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSimpleL1ReadWritex2y2TileHi) {
    for (auto& device : this->devices_) {
        const CoreCoord grid = device->compute_with_storage_grid_size();
        if (grid.x < 3 || grid.y < 3) {
            GTEST_SKIP() << "Needs a compute grid of at least 3x3 (the test targets core {2, 2}); this device has "
                         << grid.x << "x" << grid.y << ".";
        }
        size_t hi_address = device->l1_size_per_core() - (24 * 1024);
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {2, 2}, hi_address + 8 * 1024, hi_address + 16 * 1024, 2 * 1024));
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {2, 2}, hi_address + 8 * 1024, hi_address + 16 * 1024, 4 * 1024));
        ASSERT_TRUE(SimpleTiledL1WriteCBRead(device, {2, 2}, hi_address + 8 * 1024, hi_address + 16 * 1024, 6 * 1024));
    }
}

}  // namespace tt::tt_metal
