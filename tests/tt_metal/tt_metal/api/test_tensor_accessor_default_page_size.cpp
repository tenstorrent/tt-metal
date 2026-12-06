// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Verifies that TensorAccessor defaults to aligned_page_size when page_size is
// omitted from the constructor. The test kernel constructs a TensorAccessor from
// TensorAccessorArgs without providing page_size, then writes accessor.page_size
// to a DRAM output buffer. The host compares this with buffer->aligned_page_size().

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <cstdint>
#include <string>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt-metalium/vocabulary/shape2d.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <hostdevcommon/tensor_accessor/arg_config.hpp>  // tensor_accessor::ArgConfig (RuntimePageSize / IsDram)
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "device_fixture.hpp"

using namespace tt;
using namespace tt::tt_metal;

namespace {

constexpr const char* KERNEL_PATH =
    "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/tensor_accessor/report_page_size.cpp";

constexpr const char* EXPLICIT_PAGE_SIZE_KERNEL_PATH =
    "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/tensor_accessor/read_pages_explicit_page_size.cpp";

constexpr const char* RUNTIME_PAGE_SIZE_KERNEL_PATH =
    "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/tensor_accessor/report_runtime_page_size.cpp";

// A deliberately synthetic page size for the RuntimePageSize test: distinct from any buffer's
// natural aligned_page_size, so a passing assertion can only mean the value came from the common
// runtime arg (not a stale CTA, and not a re-derivation from the bound buffer).
constexpr uint32_t RUNTIME_PAGE_SIZE_SENTINEL = 0xABCD;

constexpr uint32_t OUTPUT_PAGE_SIZE = 32;
constexpr CoreCoord KERNEL_CORE(0, 0);

// Row major: 4 rows x 100 cols of uint16 → 200 bytes per page (intentionally non-aligned)
constexpr uint32_t RM_NUM_COLS = 100;
constexpr uint32_t RM_NUM_ROWS = 4;
constexpr uint32_t RM_ELEMENT_SIZE = 2;
constexpr uint32_t RM_PAGE_SIZE = RM_NUM_COLS * RM_ELEMENT_SIZE;
constexpr uint32_t RM_NUM_PAGES = RM_NUM_ROWS;
constexpr uint32_t RM_TOTAL_SIZE = RM_NUM_PAGES * RM_PAGE_SIZE;

// Tilized: 1 tile of bfloat16 → 2048 bytes per page
constexpr uint32_t TILE_H = 32;
constexpr uint32_t TILE_W = 32;
constexpr uint32_t TILE_ELEMENT_SIZE = 2;
constexpr uint32_t TILE_PAGE_SIZE = TILE_H * TILE_W * TILE_ELEMENT_SIZE;
constexpr uint32_t TILE_NUM_PAGES = 1;
constexpr uint32_t TILE_TOTAL_SIZE = TILE_NUM_PAGES * TILE_PAGE_SIZE;

std::shared_ptr<distributed::MeshBuffer> create_output_dram_buffer(distributed::MeshDevice& mesh_device) {
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = OUTPUT_PAGE_SIZE},
        {.page_size = OUTPUT_PAGE_SIZE, .buffer_type = BufferType::DRAM},
        &mesh_device);
}

void verify_default_page_size(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const distributed::MeshBuffer& input_buffer) {
    auto& cq = mesh_device->mesh_command_queue();

    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& prog = workload.get_programs().at(device_range);

    auto output_buffer = create_output_dram_buffer(*mesh_device);

    CircularBufferConfig cb_config =
        CircularBufferConfig(OUTPUT_PAGE_SIZE, {{0, tt::DataFormat::RawUInt32}}).set_page_size(0, OUTPUT_PAGE_SIZE);
    CreateCircularBuffer(prog, KERNEL_CORE, cb_config);

    std::vector<uint32_t> compile_time_args;
    TensorAccessorArgs(input_buffer).append_to(compile_time_args);
    TensorAccessorArgs(*output_buffer).append_to(compile_time_args);

    auto kernel = CreateKernel(
        prog,
        KERNEL_PATH,
        KERNEL_CORE,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = compile_time_args});

    SetRuntimeArgs(prog, kernel, KERNEL_CORE, {input_buffer.address(), output_buffer->address()});

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> result;
    distributed::EnqueueReadMeshBuffer(cq, result, output_buffer, true);

    const Buffer* input_device_buffer = input_buffer.get_reference_buffer();
    uint32_t expected_input = static_cast<uint32_t>(input_device_buffer->aligned_page_size());
    EXPECT_EQ(result[0], expected_input) << "Input TensorAccessor.page_size should default to aligned_page_size. "
                                         << "Expected: " << expected_input << ", Got: " << result[0]
                                         << ", Buffer page_size: " << input_device_buffer->page_size();

    const Buffer* output_device_buffer = output_buffer->get_reference_buffer();
    uint32_t expected_output = static_cast<uint32_t>(output_device_buffer->aligned_page_size());
    EXPECT_EQ(result[1], expected_output) << "Output TensorAccessor.page_size should default to aligned_page_size. "
                                          << "Expected: " << expected_output << ", Got: " << result[1]
                                          << ", Buffer page_size: " << output_device_buffer->page_size();
}

// With a nonzero crta_offset, the input's common runtime args come after that many decoys, the kernel gives its
// TensorAccessorArgs the offset at runtime, and builds the accessor with the 2-arg constructor.
void verify_runtime_page_size(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const distributed::MeshBuffer& input_buffer,
    uint32_t sentinel_page_size,
    uint32_t crta_offset = 0) {
    auto& cq = mesh_device->mesh_command_queue();

    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& prog = workload.get_programs().at(device_range);

    auto output_buffer = create_output_dram_buffer(*mesh_device);

    CircularBufferConfig cb_config =
        CircularBufferConfig(OUTPUT_PAGE_SIZE, {{0, tt::DataFormat::RawUInt32}}).set_page_size(0, OUTPUT_PAGE_SIZE);
    CreateCircularBuffer(prog, KERNEL_CORE, cb_config);

    // Under RuntimePageSize, the input accessor's compile-time args are only the args_config word, with
    // NO aligned-page-size word (A-collapse); the page size is its only common runtime arg.
    // The output accessor is appended normally (static); the kernel reads it at the post-A-collapse
    // offset, which only resolves correctly if the input consumed exactly one CTA word.
    std::vector<uint32_t> compile_time_args;
    std::vector<uint32_t> common_runtime_args;
    TensorAccessorArgs(input_buffer, tensor_accessor::ArgConfig::RuntimePageSize)
        .append_to(compile_time_args, common_runtime_args);
    const uint32_t input_config_word =
        (tensor_accessor::ArgConfig::IsDram | tensor_accessor::ArgConfig::RuntimePageSize).raw();
    EXPECT_EQ(compile_time_args, std::vector<uint32_t>{input_config_word});
    EXPECT_EQ(common_runtime_args, std::vector<uint32_t>{static_cast<uint32_t>(input_buffer.aligned_page_size())});
    TensorAccessorArgs(*output_buffer).append_to(compile_time_args);

    std::map<std::string, std::string> defines;
    if (crta_offset != 0) {
        defines["RUNTIME_CRTA_OFFSET"] = std::to_string(crta_offset);
    }
    auto kernel = CreateKernel(
        prog,
        RUNTIME_PAGE_SIZE_KERNEL_PATH,
        KERNEL_CORE,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = compile_time_args,
            .defines = defines});

    SetRuntimeArgs(prog, kernel, KERNEL_CORE, {input_buffer.address(), output_buffer->address()});
    // The input's dynamic page size rides common runtime arg 0 -- the channel the device accessor
    // reads via get_aligned_page_size() when the RuntimePageSize bit is set. Replace it with the
    // sentinel, so a passing check can only mean the kernel read the runtime value.
    common_runtime_args[0] = sentinel_page_size;
    // Decoys in front of the page size: an accessor that ignores the runtime offset reads one of them.
    common_runtime_args.insert(common_runtime_args.begin(), crta_offset, 0xDEAD);
    SetCommonRuntimeArgs(prog, kernel, common_runtime_args);

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> result;
    distributed::EnqueueReadMeshBuffer(cq, result, output_buffer, true);

    EXPECT_EQ(result[0], sentinel_page_size)
        << "RuntimePageSize input accessor must report the runtime (common-arg) page size, not a "
           "static CTA value. Expected sentinel "
        << sentinel_page_size << ", got " << result[0];

    uint32_t expected_output = static_cast<uint32_t>(output_buffer->get_reference_buffer()->aligned_page_size());
    EXPECT_EQ(result[1], expected_output)
        << "Output accessor page size must be intact -- proves the input's A-collapse (one fewer CTA "
           "word) did not shift the output accessor's CTA offset. Expected "
        << expected_output << ", got " << result[1];
}

// Reads every row of a ROW_MAJOR buffer through an accessor built with the unaligned row size, as kernels that pass a
// row size do. Each row must come from its own page, which sits at the aligned page size in the bank, and the read
// must move only the row: the rest of each slot keeps the kernel's 0xFF fill.
void verify_explicit_page_size(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    std::shared_ptr<distributed::MeshBuffer> input_buffer) {
    constexpr uint32_t slot_size = 256;
    static_assert(slot_size >= RM_PAGE_SIZE);
    auto& cq = mesh_device->mesh_command_queue();

    std::vector<uint16_t> input(RM_NUM_ROWS * RM_NUM_COLS);
    for (uint32_t i = 0; i < input.size(); i++) {
        input[i] = static_cast<uint16_t>(i + 1);
    }
    distributed::EnqueueWriteMeshBuffer(cq, input_buffer, input, true);

    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& prog = workload.get_programs().at(device_range);

    constexpr uint32_t output_size = RM_NUM_PAGES * slot_size;
    auto output_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = output_size},
        {.page_size = output_size, .buffer_type = BufferType::DRAM},
        mesh_device.get());

    CircularBufferConfig cb_config =
        CircularBufferConfig(output_size, {{0, tt::DataFormat::RawUInt32}}).set_page_size(0, output_size);
    CreateCircularBuffer(prog, KERNEL_CORE, cb_config);

    std::vector<uint32_t> compile_time_args;
    TensorAccessorArgs(*input_buffer).append_to(compile_time_args);
    TensorAccessorArgs(*output_buffer).append_to(compile_time_args);

    auto kernel = CreateKernel(
        prog,
        EXPLICIT_PAGE_SIZE_KERNEL_PATH,
        KERNEL_CORE,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = compile_time_args});

    SetRuntimeArgs(
        prog,
        kernel,
        KERNEL_CORE,
        {input_buffer->address(), output_buffer->address(), RM_PAGE_SIZE, RM_NUM_PAGES, slot_size});

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint16_t> result;
    distributed::EnqueueReadMeshBuffer(cq, result, output_buffer, true);

    constexpr uint32_t slot_elements = slot_size / RM_ELEMENT_SIZE;
    for (uint32_t row = 0; row < RM_NUM_ROWS; row++) {
        for (uint32_t col = 0; col < slot_elements; col++) {
            const uint16_t expected = col < RM_NUM_COLS ? input[row * RM_NUM_COLS + col] : 0xFFFF;
            ASSERT_EQ(result[row * slot_elements + col], expected) << "row " << row << ", element " << col;
        }
    }
}

std::shared_ptr<distributed::MeshBuffer> create_interleaved_buffer(
    distributed::MeshDevice& mesh_device, uint32_t page_size, uint32_t num_pages, BufferType buffer_type) {
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = num_pages * page_size},
        {.page_size = page_size, .buffer_type = buffer_type},
        &mesh_device);
}

std::shared_ptr<distributed::MeshBuffer> create_legacy_sharded_buffer(
    distributed::MeshDevice& mesh_device,
    uint32_t page_size,
    uint32_t num_pages,
    BufferType buffer_type,
    std::array<uint32_t, 2> shard_shape,
    std::array<uint32_t, 2> page_shape,
    std::array<uint32_t, 2> tensor2d_shape_in_pages) {
    CoreRangeSet shard_grid(std::set<CoreRange>({CoreRange(CoreCoord(0, 0), CoreCoord(0, 0))}));
    ShardSpecBuffer shard_spec(
        shard_grid, shard_shape, ShardOrientation::ROW_MAJOR, page_shape, tensor2d_shape_in_pages);

    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = num_pages * page_size},
        {.page_size = page_size,
         .buffer_type = buffer_type,
         .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED)},
        &mesh_device);
}

std::shared_ptr<distributed::MeshBuffer> create_nd_sharded_buffer(
    distributed::MeshDevice& mesh_device,
    uint32_t page_size,
    uint32_t total_size,
    BufferType buffer_type,
    Shape tensor_shape,
    Shape shard_shape,
    Shape2D page_shape) {
    CoreRangeSet core_range(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0)));

    auto buffer_dist_spec = BufferDistributionSpec::from_shard_spec(
        std::move(tensor_shape), std::move(shard_shape), page_shape, core_range, ShardOrientation::ROW_MAJOR);

    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = total_size},
        {
            .page_size = page_size,
            .buffer_type = buffer_type,
            .sharding_args = BufferShardingArgs(buffer_dist_spec),
        },
        &mesh_device);
}

}  // namespace

namespace tt::tt_metal {

// --- Interleaved ---

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeInterleavedDramRowMajor) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_interleaved_buffer(*mesh_device, RM_PAGE_SIZE, RM_NUM_PAGES, BufferType::DRAM);
        verify_default_page_size(mesh_device, *buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeInterleavedDramTilized) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_interleaved_buffer(*mesh_device, TILE_PAGE_SIZE, TILE_NUM_PAGES, BufferType::DRAM);
        verify_default_page_size(mesh_device, *buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeInterleavedL1RowMajor) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_interleaved_buffer(*mesh_device, RM_PAGE_SIZE, RM_NUM_PAGES, BufferType::L1);
        verify_default_page_size(mesh_device, *buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeInterleavedL1Tilized) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_interleaved_buffer(*mesh_device, TILE_PAGE_SIZE, TILE_NUM_PAGES, BufferType::L1);
        verify_default_page_size(mesh_device, *buffer);
    }
}

// --- Runtime page size (RuntimePageSize relaxation, device-side isolation) ---

TEST_F(MeshDispatchFixture, TensixTensorAccessorRuntimePageSizeInterleavedDram) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        // Input is a real interleaved row-major DRAM buffer; its address is passed to the kernel but
        // its page size is NOT -- the accessor must read the page size from the runtime sentinel.
        auto input = create_interleaved_buffer(*mesh_device, RM_PAGE_SIZE, RM_NUM_PAGES, BufferType::DRAM);
        verify_runtime_page_size(mesh_device, *input, RUNTIME_PAGE_SIZE_SENTINEL);
    }
}

// The 2-arg accessor reads the runtime page size at the common runtime arg offset its args were given.
TEST_F(MeshDispatchFixture, TensixTensorAccessorRuntimePageSizeInterleavedDramAtRuntimeOffset) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto input = create_interleaved_buffer(*mesh_device, RM_PAGE_SIZE, RM_NUM_PAGES, BufferType::DRAM);
        verify_runtime_page_size(mesh_device, *input, RUNTIME_PAGE_SIZE_SENTINEL, /*crta_offset=*/1);
    }
}

// --- Legacy Sharded ---

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeLegacyShardedDramRowMajor) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_legacy_sharded_buffer(
            *mesh_device,
            RM_PAGE_SIZE,
            RM_NUM_PAGES,
            BufferType::DRAM,
            {RM_NUM_ROWS, RM_NUM_COLS},
            {1, RM_NUM_COLS},
            {RM_NUM_PAGES, 1});
        verify_default_page_size(mesh_device, *buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeLegacyShardedDramTilized) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_legacy_sharded_buffer(
            *mesh_device, TILE_PAGE_SIZE, TILE_NUM_PAGES, BufferType::DRAM, {TILE_H, TILE_W}, {TILE_H, TILE_W}, {1, 1});
        verify_default_page_size(mesh_device, *buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeLegacyShardedL1RowMajor) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_legacy_sharded_buffer(
            *mesh_device,
            RM_PAGE_SIZE,
            RM_NUM_PAGES,
            BufferType::L1,
            {RM_NUM_ROWS, RM_NUM_COLS},
            {1, RM_NUM_COLS},
            {RM_NUM_PAGES, 1});
        verify_default_page_size(mesh_device, *buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeLegacyShardedL1Tilized) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_legacy_sharded_buffer(
            *mesh_device, TILE_PAGE_SIZE, TILE_NUM_PAGES, BufferType::L1, {TILE_H, TILE_W}, {TILE_H, TILE_W}, {1, 1});
        verify_default_page_size(mesh_device, *buffer);
    }
}

// --- ND Sharded ---

// A sharded accessor reads its page size at compile time; the host rejects RuntimePageSize for it.
TEST_F(MeshDispatchFixture, TensixTensorAccessorRuntimePageSizeRejectedForShardedBuffer) {
    for (auto& mesh_device : devices_) {
        auto buffer = create_nd_sharded_buffer(
            *mesh_device,
            RM_PAGE_SIZE,
            RM_TOTAL_SIZE,
            BufferType::DRAM,
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape2D(1, RM_NUM_COLS));
        EXPECT_THAT(
            [&]() { TensorAccessorArgs(*buffer, tensor_accessor::ArgConfig::RuntimePageSize); },
            ::testing::ThrowsMessage<std::runtime_error>(
                ::testing::HasSubstr("RuntimePageSize is not supported for a sharded buffer")));
    }
}

// A kernel that passes the unaligned row size of a sharded ROW_MAJOR buffer reads each row from its page and moves only
// the row.
TEST_F(MeshDispatchFixture, TensixTensorAccessorExplicitPageSizeNdShardedDramRowMajor) {
    for (auto& mesh_device : devices_) {
        auto buffer = create_nd_sharded_buffer(
            *mesh_device,
            RM_PAGE_SIZE,
            RM_TOTAL_SIZE,
            BufferType::DRAM,
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape2D(1, RM_NUM_COLS));
        verify_explicit_page_size(mesh_device, buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorExplicitPageSizeNdShardedL1RowMajor) {
    for (auto& mesh_device : devices_) {
        auto buffer = create_nd_sharded_buffer(
            *mesh_device,
            RM_PAGE_SIZE,
            RM_TOTAL_SIZE,
            BufferType::L1,
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape2D(1, RM_NUM_COLS));
        verify_explicit_page_size(mesh_device, buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeNdShardedDramRowMajor) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_nd_sharded_buffer(
            *mesh_device,
            RM_PAGE_SIZE,
            RM_TOTAL_SIZE,
            BufferType::DRAM,
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape2D(1, RM_NUM_COLS));
        verify_default_page_size(mesh_device, *buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeNdShardedDramTilized) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_nd_sharded_buffer(
            *mesh_device,
            TILE_PAGE_SIZE,
            TILE_TOTAL_SIZE,
            BufferType::DRAM,
            Shape({TILE_H, TILE_W}),
            Shape({TILE_H, TILE_W}),
            Shape2D(TILE_H, TILE_W));
        verify_default_page_size(mesh_device, *buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeNdShardedL1RowMajor) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_nd_sharded_buffer(
            *mesh_device,
            RM_PAGE_SIZE,
            RM_TOTAL_SIZE,
            BufferType::L1,
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape({RM_NUM_ROWS, RM_NUM_COLS}),
            Shape2D(1, RM_NUM_COLS));
        verify_default_page_size(mesh_device, *buffer);
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeNdShardedL1Tilized) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Not ported to Quasar: creates a DataMovementKernel, which Quasar rejects";
    }
    for (auto& mesh_device : devices_) {
        auto buffer = create_nd_sharded_buffer(
            *mesh_device,
            TILE_PAGE_SIZE,
            TILE_TOTAL_SIZE,
            BufferType::L1,
            Shape({TILE_H, TILE_W}),
            Shape({TILE_H, TILE_W}),
            Shape2D(TILE_H, TILE_W));
        verify_default_page_size(mesh_device, *buffer);
    }
}

}  // namespace tt::tt_metal
