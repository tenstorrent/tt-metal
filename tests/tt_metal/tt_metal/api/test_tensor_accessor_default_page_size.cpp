// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Verifies the page size a TensorAccessor works with.
//
// Default page size: a TensorAccessor built from a Metal 2.0 tensor binding, without a page size, reports the
// aligned page size of the bound tensor's buffer. The test kernel constructs a TensorAccessor from each of its two
// tensor bindings and writes each accessor's aligned page size to L1. The host compares them with
// buffer->aligned_page_size().
//
// Runtime and explicit page size: these are about TensorAccessorArgs and the TensorAccessor constructors that take
// them, which a tensor binding does not reach. Their programs are Metal 2.0 programs whose kernels get the
// compile-time and common runtime args of the host's TensorAccessorArgs as positional varargs.

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt-metalium/vocabulary/shape2d.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <hostdevcommon/tensor_accessor/arg_config.hpp>  // tensor_accessor::ArgConfig (RuntimePageSize / IsDram)
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "device_fixture.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

using namespace tt;
using namespace tt::tt_metal;

namespace test_tensor_accessor_default_page_size_ns {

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

// Row major tensor argument of the dynamic_tensor_shape test: its rows, and so its pages, are a different size from
// those of the tensor the program is made for.
constexpr uint32_t RUNTIME_RM_NUM_COLS = 60;

// Tilized: 1 tile of bfloat16 → 2048 bytes per page
constexpr uint32_t TILE_H = 32;
constexpr uint32_t TILE_W = 32;

// The second tensor of the default page size kernel: one 32-byte page.
constexpr uint32_t SECOND_TENSOR_NUM_COLS = 8;

enum class PageLayout { ROW_MAJOR, TILIZED };

DataType data_type(PageLayout page_layout) {
    return page_layout == PageLayout::ROW_MAJOR ? DataType::UINT16 : DataType::BFLOAT16;
}

PageConfig page_config(PageLayout page_layout) {
    return PageConfig(page_layout == PageLayout::ROW_MAJOR ? Layout::ROW_MAJOR : Layout::TILE);
}

// The whole tensor (which is also its single shard): 4 one-row pages, or one tile.
Shape tensor_shape(PageLayout page_layout) {
    return page_layout == PageLayout::ROW_MAJOR ? Shape{RM_NUM_ROWS, RM_NUM_COLS} : Shape{TILE_H, TILE_W};
}

TensorSpec make_interleaved_spec(PageLayout page_layout, BufferType buffer_type, const Shape& shape) {
    return TensorSpec(
        shape,
        TensorLayout(
            data_type(page_layout),
            page_config(page_layout),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, buffer_type}));
}

TensorSpec make_interleaved_spec(PageLayout page_layout, BufferType buffer_type) {
    return make_interleaved_spec(page_layout, buffer_type, tensor_shape(page_layout));
}

// Legacy (2D ShardSpec) height-sharded tensor with a single shard on core (0, 0).
TensorSpec make_legacy_sharded_spec(PageLayout page_layout, BufferType buffer_type) {
    const Shape shape = tensor_shape(page_layout);
    MemoryConfig memory_config{
        TensorMemoryLayout::HEIGHT_SHARDED,
        buffer_type,
        ShardSpec{CoreRangeSet(CoreRange(CoreCoord(0, 0))), {shape[0], shape[1]}, ShardOrientation::ROW_MAJOR}};
    return TensorSpec(shape, TensorLayout(data_type(page_layout), page_config(page_layout), memory_config));
}

// ND-sharded (NdShardSpec) tensor with a single shard on core (0, 0).
TensorSpec make_nd_sharded_spec(PageLayout page_layout, BufferType buffer_type) {
    const Shape shape = tensor_shape(page_layout);
    // CONTIGUOUS_1D has no legacy 2D equivalent, so the TensorSpec stays ND-sharded only (it does not also get a
    // legacy ShardSpec, which would make this the same case as make_legacy_sharded_spec).
    NdShardSpec nd_shard_spec{
        .shard_shape = shape,
        .grid = CoreRangeSet(CoreRange(CoreCoord(0, 0))),
        .orientation = ShardOrientation::ROW_MAJOR,
        .shard_distribution_strategy = ShardDistributionStrategy::CONTIGUOUS_1D,
    };
    MemoryConfig memory_config{buffer_type, nd_shard_spec};
    return TensorSpec(shape, TensorLayout(data_type(page_layout), page_config(page_layout), memory_config));
}

// The default page size kernel's second tensor: an interleaved DRAM tensor of one 32-byte page.
TensorSpec make_second_tensor_spec() {
    return TensorSpec(
        Shape{1, SECOND_TENSOR_NUM_COLS},
        TensorLayout(
            DataType::UINT32,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

uint32_t aligned_page_size(const MeshTensor& tensor) {
    return static_cast<uint32_t>(tensor.mesh_buffer().get_reference_buffer()->aligned_page_size());
}

// The processor and NOC are Wormhole/Blackhole settings; Quasar ignores them.
DataMovementHardwareConfig data_movement_config() {
    return DataMovementHardwareConfig{
        .config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
            },
    };
}

// The kernels that report two page sizes write them at the start of the L1 allocator region of their core. Their
// programs have no dataflow buffers or scratchpads there, and the buffers are not read or written.
uint32_t report_address(const distributed::MeshDevice& mesh_device) {
    return mesh_device.allocator()->get_base_allocator_addr(HalMemType::L1);
}

// Every reporting test reports at the same address: clear it, so that only what this run's kernel wrote can pass.
void clear_report(distributed::MeshDevice& mesh_device, uint32_t result_addr) {
    std::vector<uint32_t> cleared_result{0, 0};
    slow_dispatch::WriteToL1(mesh_device, KERNEL_CORE, result_addr, cleared_result);
}

void run_program(distributed::MeshDevice& mesh_device, Program program) {
    auto& cq = mesh_device.mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);
}

std::vector<uint32_t> read_report(distributed::MeshDevice& mesh_device, uint32_t result_addr) {
    std::vector<uint32_t> result;
    slow_dispatch::ReadFromL1(mesh_device, KERNEL_CORE, result_addr, 2 * sizeof(uint32_t), result);
    return result;
}

// Runs the kernel with two tensor bindings: "input_tensor", declared with input_parameter_spec (and
// input_relaxations) and given a tensor of input_argument_spec, and "second_tensor". Checks that the TensorAccessor
// of each binding reports the aligned page size of the buffer of the tensor it was given.
void verify_page_sizes(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const TensorSpec& input_parameter_spec,
    const TensorSpec& input_argument_spec,
    const TensorSpecRelaxations& input_relaxations) {
    const TensorSpec second_tensor_spec = make_second_tensor_spec();
    MeshTensor input_tensor = MeshTensor::allocate_on_device(*mesh_device, input_argument_spec);
    MeshTensor second_tensor = MeshTensor::allocate_on_device(*mesh_device, second_tensor_spec);

    const KernelSpecName KERNEL{"report_page_size"};
    const TensorParamName INPUT_TENSOR{"input_tensor"};
    const TensorParamName SECOND_TENSOR{"second_tensor"};
    const NodeCoord node{KERNEL_CORE.x, KERNEL_CORE.y};

    KernelSpec kernel_spec{
        .unique_id = KERNEL,
        .source = KERNEL_PATH,
        .num_threads = 1,
        .tensor_bindings =
            {{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "input_tensor"},
             {.tensor_parameter_name = SECOND_TENSOR, .accessor_name = "second_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"result_addr"}},
        .hw_config = data_movement_config(),
    };
    ProgramSpec spec{
        .name = "tensor_accessor_page_size",
        .kernels = {kernel_spec},
        .tensor_parameters =
            {TensorParameter{.unique_id = INPUT_TENSOR, .spec = input_parameter_spec, .relaxations = input_relaxations},
             TensorParameter{.unique_id = SECOND_TENSOR, .spec = second_tensor_spec}},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {KERNEL}, .target_nodes = node}},
    };
    Program program = Program(*mesh_device, spec);

    const uint32_t result_addr = report_address(*mesh_device);

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"result_addr", result_addr}}),
    }};
    run_args.tensor_args = {
        {INPUT_TENSOR, TensorArgument{input_tensor}},
        {SECOND_TENSOR, TensorArgument{second_tensor}},
    };
    program.set_program_run_args(run_args);

    clear_report(*mesh_device, result_addr);
    run_program(*mesh_device, std::move(program));
    const std::vector<uint32_t> result = read_report(*mesh_device, result_addr);
    ASSERT_EQ(result.size(), 2u);

    const uint32_t expected_input = aligned_page_size(input_tensor);
    EXPECT_EQ(result[0], expected_input)
        << "Input TensorAccessor page size should be the aligned page size of the bound tensor's buffer. "
        << "Expected: " << expected_input << ", Got: " << result[0]
        << ", Buffer page_size: " << input_tensor.mesh_buffer().get_reference_buffer()->page_size();

    const uint32_t expected_second = aligned_page_size(second_tensor);
    EXPECT_EQ(result[1], expected_second)
        << "Second TensorAccessor page size should be the aligned page size of the bound tensor's buffer. "
        << "Expected: " << expected_second << ", Got: " << result[1]
        << ", Buffer page_size: " << second_tensor.mesh_buffer().get_reference_buffer()->page_size();
}

void verify_default_page_size(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const TensorSpec& input_spec) {
    verify_page_sizes(mesh_device, input_spec, input_spec, TensorSpecRelaxations{});
}

std::shared_ptr<distributed::MeshBuffer> create_output_dram_buffer(distributed::MeshDevice& mesh_device) {
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = OUTPUT_PAGE_SIZE},
        {.page_size = OUTPUT_PAGE_SIZE, .buffer_type = BufferType::DRAM},
        &mesh_device);
}

// With a nonzero crta_offset, the input's common runtime args come after that many decoys, the kernel gives its
// TensorAccessorArgs the offset at runtime, and builds the accessor with the 2-arg constructor.
void verify_runtime_page_size(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const distributed::MeshBuffer& input_buffer,
    uint32_t sentinel_page_size,
    uint32_t crta_offset = 0) {
    auto output_buffer = create_output_dram_buffer(*mesh_device);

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

    // The input's dynamic page size rides common runtime arg 0 -- the channel the device accessor
    // reads via get_aligned_page_size() when the RuntimePageSize bit is set. Replace it with the
    // sentinel, so a passing check can only mean the kernel read the runtime value.
    common_runtime_args[0] = sentinel_page_size;
    // Decoys in front of the page size: an accessor that ignores the runtime offset reads one of them.
    common_runtime_args.insert(common_runtime_args.begin(), crta_offset, 0xDEAD);

    KernelSpec::CompilerOptions::Defines defines;
    if (crta_offset != 0) {
        defines.emplace("RUNTIME_CRTA_OFFSET", std::to_string(crta_offset));
    }

    const KernelSpecName KERNEL{"report_runtime_page_size"};
    const NodeCoord node{KERNEL_CORE.x, KERNEL_CORE.y};

    // The accessor args are positional, as TensorAccessorArgs produces them: they are the kernel's compile-time
    // varargs and common runtime varargs. The kernel has no named common runtime args and no tensor bindings, so
    // its common runtime varargs start at common runtime arg 0, which is where its TensorAccessorArgs look.
    KernelSpec kernel_spec{
        .unique_id = KERNEL,
        .source = RUNTIME_PAGE_SIZE_KERNEL_PATH,
        .num_threads = 1,
        .compiler_options = {.defines = defines},
        .runtime_arg_schema = {.runtime_arg_names = {"input_addr", "output_addr", "result_addr"}},
        .hw_config = data_movement_config(),
        .advanced_options =
            experimental::KernelAdvancedOptions{
                .num_common_runtime_varargs = static_cast<uint32_t>(common_runtime_args.size()),
                .compile_time_varargs = compile_time_args,
            },
    };
    ProgramSpec spec{
        .name = "tensor_accessor_runtime_page_size",
        .kernels = {kernel_spec},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {KERNEL}, .target_nodes = node}},
    };
    Program program = Program(*mesh_device, spec);

    const uint32_t result_addr = report_address(*mesh_device);

    ProgramRunArgs::KernelRunArgs kernel_run_args{
        .kernel = KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            node,
            {{"input_addr", static_cast<uint32_t>(input_buffer.address())},
             {"output_addr", static_cast<uint32_t>(output_buffer->address())},
             {"result_addr", result_addr}}),
    };
    kernel_run_args.advanced_options.common_runtime_varargs = common_runtime_args;
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {kernel_run_args};
    program.set_program_run_args(run_args);

    clear_report(*mesh_device, result_addr);
    run_program(*mesh_device, std::move(program));
    const std::vector<uint32_t> result = read_report(*mesh_device, result_addr);
    ASSERT_EQ(result.size(), 2u);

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
    auto& cq = mesh_device->mesh_command_queue(0);

    std::vector<uint16_t> input(RM_NUM_ROWS * RM_NUM_COLS);
    for (uint32_t i = 0; i < input.size(); i++) {
        input[i] = static_cast<uint16_t>(i + 1);
    }
    distributed::EnqueueWriteMeshBuffer(cq, input_buffer, input, true);

    constexpr uint32_t output_size = RM_NUM_PAGES * slot_size;
    auto output_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = output_size},
        {.page_size = output_size, .buffer_type = BufferType::DRAM},
        mesh_device.get());

    // The accessor args are positional, as TensorAccessorArgs produces them: they are the kernel's compile-time
    // varargs. A tensor binding would not do: the kernel could not give its accessor a page size.
    std::vector<uint32_t> compile_time_args;
    TensorAccessorArgs(*input_buffer).append_to(compile_time_args);
    TensorAccessorArgs(*output_buffer).append_to(compile_time_args);

    const KernelSpecName KERNEL{"read_pages_explicit_page_size"};
    const ScratchpadSpecName SLOTS{"slots"};
    const NodeCoord node{KERNEL_CORE.x, KERNEL_CORE.y};

    KernelSpec kernel_spec{
        .unique_id = KERNEL,
        .source = EXPLICIT_PAGE_SIZE_KERNEL_PATH,
        .num_threads = 1,
        .scratchpad_bindings = {{.scratchpad_spec_name = SLOTS, .accessor_name = "slots"}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"input_addr", "output_addr", "input_page_size", "num_pages", "slot_size"}},
        .hw_config = data_movement_config(),
        .advanced_options = experimental::KernelAdvancedOptions{.compile_time_varargs = compile_time_args},
    };
    // The slots take the place of the Gen 1 kernel's circular buffer page: L1 the kernel reads the pages into.
    ProgramSpec spec{
        .name = "tensor_accessor_explicit_page_size",
        .kernels = {kernel_spec},
        .scratchpads = {ScratchpadSpec{.unique_id = SLOTS, .size_per_node = output_size}},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {KERNEL}, .target_nodes = node}},
    };
    Program program = Program(*mesh_device, spec);

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            node,
            {{"input_addr", static_cast<uint32_t>(input_buffer->address())},
             {"output_addr", static_cast<uint32_t>(output_buffer->address())},
             {"input_page_size", RM_PAGE_SIZE},
             {"num_pages", RM_NUM_PAGES},
             {"slot_size", slot_size}}),
    }};
    program.set_program_run_args(run_args);

    run_program(*mesh_device, std::move(program));

    std::vector<uint16_t> result;
    distributed::EnqueueReadMeshBuffer(cq, result, output_buffer, true);

    constexpr uint32_t slot_elements = slot_size / RM_ELEMENT_SIZE;
    ASSERT_EQ(result.size(), RM_NUM_ROWS * slot_elements);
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

// --- Interleaved ---

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeInterleavedDramRowMajor) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_interleaved_spec(PageLayout::ROW_MAJOR, BufferType::DRAM));
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeInterleavedDramTilized) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_interleaved_spec(PageLayout::TILIZED, BufferType::DRAM));
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeInterleavedL1RowMajor) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_interleaved_spec(PageLayout::ROW_MAJOR, BufferType::L1));
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeInterleavedL1Tilized) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_interleaved_spec(PageLayout::TILIZED, BufferType::L1));
    }
}

// --- Runtime page size (RuntimePageSize relaxation, device-side isolation) ---

TEST_F(MeshDispatchFixture, TensixTensorAccessorRuntimePageSizeInterleavedDram) {
    for (auto& mesh_device : devices_) {
        // Input is a real interleaved row-major DRAM buffer; its address is passed to the kernel but
        // its page size is NOT -- the accessor must read the page size from the runtime sentinel.
        auto input = create_interleaved_buffer(*mesh_device, RM_PAGE_SIZE, RM_NUM_PAGES, BufferType::DRAM);
        verify_runtime_page_size(mesh_device, *input, RUNTIME_PAGE_SIZE_SENTINEL);
    }
}

// The 2-arg accessor reads the runtime page size at the common runtime arg offset its args were given.
TEST_F(MeshDispatchFixture, TensixTensorAccessorRuntimePageSizeInterleavedDramAtRuntimeOffset) {
    for (auto& mesh_device : devices_) {
        auto input = create_interleaved_buffer(*mesh_device, RM_PAGE_SIZE, RM_NUM_PAGES, BufferType::DRAM);
        verify_runtime_page_size(mesh_device, *input, RUNTIME_PAGE_SIZE_SENTINEL, /*crta_offset=*/1);
    }
}

// --- Runtime page size of a tensor binding (the dynamic_tensor_shape relaxation of a tensor parameter) ---

// The program is made for an interleaved row-major tensor of RM_NUM_COLS columns, with dynamic_tensor_shape, and
// is given one of RUNTIME_RM_NUM_COLS columns. With that relaxation the page size of an interleaved row-major
// tensor is not compiled into the kernel but delivered at run time (this is how Metal 2.0 sets RuntimePageSize), so
// the accessor must report the page size of the tensor it was given, and the second accessor's page size must be
// intact.
TEST_F(MeshDispatchFixture, TensixTensorAccessorRuntimePageSizeDynamicTensorShapeInterleavedDram) {
    for (auto& mesh_device : devices_) {
        const TensorSpec parameter_spec = make_interleaved_spec(PageLayout::ROW_MAJOR, BufferType::DRAM);
        const TensorSpec argument_spec =
            make_interleaved_spec(PageLayout::ROW_MAJOR, BufferType::DRAM, Shape{RM_NUM_ROWS, RUNTIME_RM_NUM_COLS});
        ASSERT_NE(
            aligned_page_size(MeshTensor::allocate_on_device(*mesh_device, parameter_spec)),
            aligned_page_size(MeshTensor::allocate_on_device(*mesh_device, argument_spec)))
            << "Test setup error: the two tensors must have different aligned page sizes";
        verify_page_sizes(
            mesh_device, parameter_spec, argument_spec, TensorSpecRelaxations{.dynamic_tensor_shape = true});
    }
}

// --- Legacy Sharded ---

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeLegacyShardedDramRowMajor) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_legacy_sharded_spec(PageLayout::ROW_MAJOR, BufferType::DRAM));
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeLegacyShardedDramTilized) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_legacy_sharded_spec(PageLayout::TILIZED, BufferType::DRAM));
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeLegacyShardedL1RowMajor) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_legacy_sharded_spec(PageLayout::ROW_MAJOR, BufferType::L1));
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeLegacyShardedL1Tilized) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_legacy_sharded_spec(PageLayout::TILIZED, BufferType::L1));
    }
}

// --- ND Sharded ---

// A sharded accessor reads its page size at compile time; the host rejects RuntimePageSize for it.
// (Host-only: no program is made.)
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
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_nd_sharded_spec(PageLayout::ROW_MAJOR, BufferType::DRAM));
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeNdShardedDramTilized) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_nd_sharded_spec(PageLayout::TILIZED, BufferType::DRAM));
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeNdShardedL1RowMajor) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_nd_sharded_spec(PageLayout::ROW_MAJOR, BufferType::L1));
    }
}

TEST_F(MeshDispatchFixture, TensixTensorAccessorDefaultPageSizeNdShardedL1Tilized) {
    for (auto& mesh_device : devices_) {
        verify_default_page_size(mesh_device, make_nd_sharded_spec(PageLayout::TILIZED, BufferType::L1));
    }
}

}  // namespace test_tensor_accessor_default_page_size_ns
