// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <enchantum/enchantum.hpp>
#include <tt-metalium/data_formats/bfloat4.hpp>
#include <tt-metalium/data_formats/bfloat8.hpp>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "debug_tools_fixture.hpp"
#include "print_tile_helpers.hpp"
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include "impl/context/metal_context.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

//////////////////////////////////////////////////////////////////////////////////////////
// A test checking that DEVICE_PRINT prints multiple tiles correctly.
//////////////////////////////////////////////////////////////////////////////////////////
using namespace tt;
using namespace tt::tt_metal;

namespace CMAKE_UNIQUE_NAMESPACE {

namespace {

constexpr uint32_t elements_in_tile = 32 * 32;

/* Number of tiles in a circular buffer. The kernels will print num_tiles tiles. */
constexpr uint32_t num_tiles = 4;

void RunTest(
    DevicePrintFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    tt::DataFormat data_format) {
    // Set up program + CQ, run on just one core
    constexpr CoreCoord core = {0, 0};
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);
    auto& cq = mesh_device->mesh_command_queue(0);

    /* Creating input CB. Page size of CB = tile size. Each tile is a separate page for CB. */
    uint32_t tile_size = tt::tile_size(data_format);
    CircularBufferConfig cb_src0_config = CircularBufferConfig(tile_size * num_tiles, {{CBIndex::c_0, data_format}})
                                              .set_page_size(CBIndex::c_0, tile_size);
    tt_metal::CreateCircularBuffer(program_, core, cb_src0_config);

    distributed::DeviceLocalBufferConfig dram_config{.page_size = tile_size, .buffer_type = tt_metal::BufferType::DRAM};
    dram_config.sharding_args = BufferShardingArgs(std::nullopt, TensorMemoryLayout::INTERLEAVED);

    distributed::ReplicatedBufferConfig buffer_config{.size = tile_size * num_tiles};
    auto src_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t dram_buffer_src_addr = src_dram_buffer->address();

    KernelHandle brisc_print_kernel_id = CreateKernel(
        program_,
        tt_metal::MetalContext::instance().rtoptions().get_root_dir() +
            "tests/tt_metal/tt_metal/test_kernels/device_print/print_tiles_multiple_brisc.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

    bool is_tilized = (data_format == tt::DataFormat::Bfp8_b) || (data_format == tt::DataFormat::Bfp4_b);
    tt_metal::SetRuntimeArgs(
        program_, brisc_print_kernel_id, core, {dram_buffer_src_addr, (std::uint32_t)0, is_tilized, num_tiles});

    using tt::tt_metal::test::dprint::GenerateInputTileWithOffset;

    std::vector<uint32_t> u32_vec{};
    std::string expected_output_write;
    std::string expected_output_read;

    /* Generating input tiles so that all numbers are consecutive in the uint32_t representation.
       Tile with i=0 starts at 0, tile with i=1 starts at tile_size, etc.
    */
    for (int i = 0; i < num_tiles; i++) {
        std::vector<uint32_t> tile = GenerateInputTileWithOffset(data_format, i * elements_in_tile);

        u32_vec.insert(u32_vec.end(), tile.begin(), tile.end());

        using tt::tt_metal::test::dprint::GenerateExpectedData;
        std::string golden_output = GenerateExpectedData(data_format, tile);
        expected_output_write += fmt::format("Write tile {}:{}\n", i, golden_output);
        expected_output_read += fmt::format("Read tile {}:{}\n", i, golden_output);
    }

    distributed::WriteShard(cq, src_dram_buffer, u32_vec, zero_coord, true);
    const ChipId device_id = mesh_device->get_device_ids()[0];
    DevicePrintSeparateFilesFixture::remove_output_files(device_id);
    fixture->RunProgram(mesh_device, workload);

    auto filename = DevicePrintSeparateFilesFixture::output_file_name(device_id, "BRISC");
    auto expected_output = expected_output_write + expected_output_read;

    EXPECT_TRUE(FilesMatchesString(filename, expected_output));
}

// Prints every tile of a full CB by its index from the read pointer. The read pointer starts one page into the ring,
// so the last tile is in the ring's first page. Then prints through a read pointer moved to the next CB.
void RunRingEndTest(
    DevicePrintFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    tt::DataFormat data_format) {
    constexpr CoreCoord core = {0, 0};
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);
    auto& cq = mesh_device->mesh_command_queue(0);

    uint32_t tile_size = tt::tile_size(data_format);
    CircularBufferConfig cb_src0_config = CircularBufferConfig(tile_size * num_tiles, {{CBIndex::c_0, data_format}})
                                              .set_page_size(CBIndex::c_0, tile_size);
    tt_metal::CreateCircularBuffer(program_, core, cb_src0_config);
    CircularBufferConfig cb_other_config =
        CircularBufferConfig(tile_size, {{CBIndex::c_1, data_format}}).set_page_size(CBIndex::c_1, tile_size);
    tt_metal::CreateCircularBuffer(program_, core, cb_other_config);

    distributed::DeviceLocalBufferConfig dram_config{.page_size = tile_size, .buffer_type = tt_metal::BufferType::DRAM};
    dram_config.sharding_args = BufferShardingArgs(std::nullopt, TensorMemoryLayout::INTERLEAVED);
    distributed::ReplicatedBufferConfig buffer_config{.size = tile_size * num_tiles};
    auto src_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());

    KernelHandle brisc_print_kernel_id = CreateKernel(
        program_,
        tt_metal::MetalContext::instance().rtoptions().get_root_dir() +
            "tests/tt_metal/tt_metal/test_kernels/device_print/print_tiles_ring_end_brisc.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    bool is_tilized = (data_format == tt::DataFormat::Bfp8_b) || (data_format == tt::DataFormat::Bfp4_b);
    tt_metal::SetRuntimeArgs(
        program_,
        brisc_print_kernel_id,
        core,
        {static_cast<uint32_t>(src_dram_buffer->address()), (std::uint32_t)0, is_tilized, num_tiles});

    std::vector<uint32_t> u32_vec{};
    std::string expected_output;
    std::string expected_first_tile;
    for (int i = 0; i < num_tiles; i++) {
        std::vector<uint32_t> tile =
            tt::tt_metal::test::dprint::GenerateInputTileWithOffset(data_format, i * elements_in_tile);
        u32_vec.insert(u32_vec.end(), tile.begin(), tile.end());
        const auto printed = tt::tt_metal::test::dprint::GenerateExpectedData(data_format, tile);
        if (i == 0) {
            expected_first_tile = printed;
        }
        expected_output += fmt::format("Read tile {}:{}\n", i, printed);
    }
    expected_output += fmt::format("Moved read pointer:{}\n", expected_first_tile);

    distributed::WriteShard(cq, src_dram_buffer, u32_vec, zero_coord, true);
    const ChipId device_id = mesh_device->get_device_ids()[0];
    DevicePrintSeparateFilesFixture::remove_output_files(device_id);
    fixture->RunProgram(mesh_device, workload);

    EXPECT_TRUE(
        FilesMatchesString(DevicePrintSeparateFilesFixture::output_file_name(device_id, "BRISC"), expected_output));
}

struct TestParams {
    tt::DataFormat data_format;
};

class DevicePrintTilesMultipleFixture : public DevicePrintSeparateFilesFixture,
                                        public ::testing::WithParamInterface<TestParams> {
protected:
    void SetUp() override {
        DevicePrintSeparateFilesFixture::SetUp();
        if (this->arch_ == tt::ARCH::QUASAR) {
            GTEST_SKIP() << "Quasar: this test builds its kernels with CreateKernel(), which Quasar rejects; it needs "
                            "porting to ProgramSpec";
        }
    }
};

INSTANTIATE_TEST_SUITE_P(
    DevicePrintTilesMultipleTests,
    DevicePrintTilesMultipleFixture,
    ::testing::Values(
        TestParams{tt::DataFormat::Float32},
        TestParams{tt::DataFormat::Float16_b},
        TestParams{tt::DataFormat::Bfp4_b},
        TestParams{tt::DataFormat::Bfp8_b},
        TestParams{tt::DataFormat::Int8},
        TestParams{tt::DataFormat::Int32},
        TestParams{tt::DataFormat::UInt8},
        TestParams{tt::DataFormat::UInt16},
        TestParams{tt::DataFormat::UInt32}),
    [](const ::testing::TestParamInfo<DevicePrintTilesMultipleFixture::ParamType>& info) {
        return std::string(enchantum::to_string(info.param.data_format));
    });

TEST_P(DevicePrintTilesMultipleFixture, TestPrintTilesPastRingEnd) {
    for (auto& mesh_device : this->devices_) {
        this->RunTestOnDevice(
            [&](DevicePrintFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
                RunRingEndTest(fixture, mesh_device, GetParam().data_format);
            },
            mesh_device);
    }
}

TEST_P(DevicePrintTilesMultipleFixture, TestPrintTilesMultiple) {
    for (auto& mesh_device : this->devices_) {
        this->RunTestOnDevice(
            [&](DevicePrintFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
                RunTest(fixture, mesh_device, GetParam().data_format);
            },
            mesh_device);
    }
}

}  // namespace

}  // namespace CMAKE_UNIQUE_NAMESPACE
