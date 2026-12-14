// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "common/command_queue_fixture.hpp"

#include <chrono>
#include <cerrno>
#include <cstdint>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt_stl/span.hpp>
#include "test_common.hpp"
#include "impl/data_format/bfloat16_utils.hpp"

//////////////////////////////////////////////////////////////////////////////////////////
// TODO: explain what test does
//////////////////////////////////////////////////////////////////////////////////////////
using std::vector;
using namespace tt;
using namespace tt::tt_metal;

// Named (not anonymous) so helper names cannot collide with other tests in the unity build.
namespace test_interleaved_layouts_ns {

const DFBSpecName INPUT_DFB{"input_dfb"};
const DFBSpecName OUTPUT_DFB{"output_dfb"};
const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};
const TensorParamName SRC_TENSOR{"src_tensor"};
const TensorParamName DST_TENSOR{"dst_tensor"};

// Wormhole/Blackhole pick the processor/noc through config_1xx; Quasar ignores it and runs the DFBs with explicit
// sync (the kernels do their own reserve/push/wait/pop).
DataMovementHardwareConfig make_dm_config(tt::ARCH arch, DataMovementProcessor processor, NOC noc) {
    if (arch == tt::ARCH::QUASAR) {
        return DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    }
    return DataMovementHardwareConfig{
        .config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = processor,
                .noc = noc,
            },
    };
}

DataflowBufferSpec make_dfb_spec(const DFBSpecName& name, uint32_t num_entries, uint32_t entry_size) {
    return DataflowBufferSpec{
        .unique_id = name,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
}

// eltwise copy of num_tiles tiles from INPUT_DFB to OUTPUT_DFB.
KernelSpec make_copy_compute_spec(uint32_t num_tiles) {
    return KernelSpec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(INPUT_DFB, "in"), ProducerOf(OUTPUT_DFB, "out")},
        .compile_time_args = {{"per_core_tile_cnt", num_tiles}},
        .hw_config = ComputeHardwareConfig{},
    };
}

// An interleaved buffer the kernels reach through a tensor binding. A tensor binding needs a MeshTensor, so the
// MeshTensor takes over the MeshBuffer the test allocated (same size, page size and buffer type as before). `io` is a
// non-owning MeshBuffer over the same memory, which keeps the test writing and reading through the command queue.
struct InterleavedTensor {
    MeshTensor tensor;
    std::shared_ptr<distributed::MeshBuffer> io;
};

InterleavedTensor make_interleaved_tensor(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const distributed::ReplicatedBufferConfig& buffer_config,
    const distributed::DeviceLocalBufferConfig& device_local_config) {
    auto buffer = distributed::MeshBuffer::create(buffer_config, device_local_config, mesh_device.get());

    // Flat 2D UINT32 page layout: one page per row. The element type is UINT32 only so the buffer is seen as raw page
    // storage; the kernels move whole pages and never interpret the elements.
    const uint32_t num_pages = static_cast<uint32_t>(buffer_config.size / device_local_config.page_size);
    const uint32_t page_size_words = static_cast<uint32_t>(device_local_config.page_size / sizeof(uint32_t));
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, device_local_config.buffer_type};
    auto tensor_layout = TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config);
    MeshTensor tensor =
        MeshTensor::from_buffer(std::move(*buffer), TensorSpec(Shape{num_pages, page_size_words}, tensor_layout));

    auto io = distributed::MeshBuffer::create(
        buffer_config, device_local_config, mesh_device.get(), tensor.mesh_buffer().address());
    return InterleavedTensor{.tensor = std::move(tensor), .io = std::move(io)};
}

bool test_write_interleaved_sticks_and_then_read_interleaved_sticks(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, distributed::MeshCommandQueue& cq) {
    /*
        This test just writes sticks in a interleaved fashion to DRAM and then reads back to ensure
        they were written correctly
    */
    bool pass = true;

    try {
        int num_sticks = 256;
        int num_elements_in_stick = 1024;
        int stick_size = num_elements_in_stick * 2;
        uint32_t dram_buffer_size =
            num_sticks * stick_size;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels

        std::vector<uint32_t> src_vec = create_arange_vector_of_bfloat16(dram_buffer_size, false);

        distributed::DeviceLocalBufferConfig device_local_config{
            .page_size = (uint64_t)stick_size,
            .buffer_type = tt_metal::BufferType::DRAM,
        };

        distributed::ReplicatedBufferConfig buffer_config{
            .size = dram_buffer_size,
        };

        auto sticks_buffer = distributed::MeshBuffer::create(buffer_config, device_local_config, mesh_device.get());

        distributed::EnqueueWriteMeshBuffer(cq, sticks_buffer, src_vec, false);

        vector<uint32_t> dst_vec;
        distributed::ReadShard(cq, dst_vec, sticks_buffer, distributed::MeshCoordinate(0, 0));

        pass &= (src_vec == dst_vec);
    } catch (const std::exception& e) {
        pass = false;
        // Capture the exception error message
        log_error(LogTest, "{}", e.what());
        // Capture system call errors that may have returned from driver/kernel
        log_error(LogTest, "System error message: {}", std::strerror(errno));
    }

    return pass;
}

bool interleaved_stick_reader_single_bank_tilized_writer_datacopy_test(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, distributed::MeshCommandQueue& cq) {
    bool pass = true;

    try {
        const NodeCoord node{0, 0};

        uint32_t single_tile_size = 2 * 1024;

        int num_sticks = 256;
        int num_elements_in_stick = 1024;
        int stick_size = num_elements_in_stick * 2;

        int num_tiles_c = stick_size / 64;

        // In this test, we are reading in sticks, but tilizing on the fly
        // and then writing tiles back to DRAM
        int num_output_tiles = (num_sticks * num_elements_in_stick) / 1024;

        uint32_t dram_buffer_size =
            num_sticks * stick_size;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels

        distributed::DeviceLocalBufferConfig src_device_local_config{
            .page_size = (uint64_t)stick_size,
            .buffer_type = tt_metal::BufferType::DRAM,
        };
        distributed::ReplicatedBufferConfig src_buffer_config{
            .size = dram_buffer_size,
        };

        distributed::DeviceLocalBufferConfig dst_device_local_config{
            .page_size = dram_buffer_size,
            .buffer_type = tt_metal::BufferType::DRAM,
        };
        distributed::ReplicatedBufferConfig dst_buffer_config{
            .size = dram_buffer_size,
        };

        // One DRAM page per stick.
        auto src = make_interleaved_tensor(mesh_device, src_buffer_config, src_device_local_config);

        auto dst_dram_buffer =
            distributed::MeshBuffer::create(dst_buffer_config, dst_device_local_config, mesh_device.get());
        uint32_t dram_buffer_dst_addr = dst_dram_buffer->address();

        // input DFB is larger than the output DFB, to test the backpressure from the output DFB all the way into the
        // input DFB. DFB_out size = 1 forces the serialization of packer and writer kernel, generating backpressure to
        // math kernel, input DFB and reader
        uint32_t num_input_tiles = num_tiles_c;

        KernelSpec reader_spec{
            .unique_id = READER,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_stick_layout_8bank.cpp",
            .num_threads = 1,
            .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
            .tensor_bindings = {{.tensor_parameter_name = SRC_TENSOR, .accessor_name = "src_tensor"}},
            .runtime_arg_schema = {.runtime_arg_names = {"num_sticks", "stick_size"}},
            .hw_config = make_dm_config(
                mesh_device->arch(), tt_metal::DataMovementProcessor::RISCV_1, tt_metal::NOC::RISCV_1_default),
        };

        KernelSpec writer_spec{
            .unique_id = WRITER,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
            .num_threads = 1,
            .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
            .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
            .hw_config = make_dm_config(
                mesh_device->arch(), tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::RISCV_0_default),
        };

        KernelSpec compute_spec = make_copy_compute_spec(uint(num_output_tiles));

        WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node};
        ProgramSpec spec{
            .name = "interleaved_stick_reader_single_bank_tilized_writer",
            .kernels = {reader_spec, writer_spec, compute_spec},
            .dataflow_buffers =
                {make_dfb_spec(INPUT_DFB, num_input_tiles, single_tile_size),
                 make_dfb_spec(OUTPUT_DFB, 1, single_tile_size)},
            .tensor_parameters = {{.unique_id = SRC_TENSOR, .spec = src.tensor.tensor_spec()}},
            .work_units = {wu},
        };
        tt_metal::Program program = Program(*mesh_device, spec);

        ////////////////////////////////////////////////////////////////////////////
        //                      Compile Application
        ////////////////////////////////////////////////////////////////////////////

        ////////////////////////////////////////////////////////////////////////////
        //                      Execute Application
        ////////////////////////////////////////////////////////////////////////////
        std::vector<uint32_t> src_vec = create_arange_vector_of_bfloat16(dram_buffer_size, false);

        distributed::EnqueueWriteMeshBuffer(cq, src.io, src_vec, false);

        ProgramRunArgs params;
        params.kernel_run_args = {
            ProgramRunArgs::KernelRunArgs{
                .kernel = READER,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node, {{"num_sticks", (uint32_t)num_sticks}, {"stick_size", (uint32_t)stick_size}}),
            },
            ProgramRunArgs::KernelRunArgs{
                .kernel = WRITER,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node,
                    {{"dst_addr", dram_buffer_dst_addr}, {"bank_id", 0u}, {"num_tiles", (uint32_t)num_output_tiles}}),
            },
            ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        };
        params.tensor_args = {{SRC_TENSOR, ProgramRunArgs::TensorArgument{src.tensor}}};
        program.set_program_run_args(params);

        distributed::MeshWorkload mesh_workload;
        mesh_workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(cq, mesh_workload, false);

        std::vector<uint32_t> result_vec;
        distributed::ReadShard(cq, result_vec, dst_dram_buffer, distributed::MeshCoordinate(0, 0));
        ////////////////////////////////////////////////////////////////////////////
        //                      Validation & Teardown
        ////////////////////////////////////////////////////////////////////////////

        pass &= (src_vec == result_vec);

        if (not pass) {
            std::cout << "GOLDEN" << std::endl;
            print_vec_of_uint32_as_packed_bfloat16(src_vec, num_output_tiles);

            std::cout << "RESULT" << std::endl;
            print_vec_of_uint32_as_packed_bfloat16(result_vec, num_output_tiles);
        }

    } catch (const std::exception& e) {
        pass = false;
        // Capture the exception error message
        log_error(LogTest, "{}", e.what());
        // Capture system call errors that may have returned from driver/kernel
        log_error(LogTest, "System error message: {}", std::strerror(errno));
    }

    return pass;
}

// Placeholder tests removed - were not implemented

bool interleaved_tilized_reader_interleaved_stick_writer_datacopy_test(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, distributed::MeshCommandQueue& cq) {
    bool pass = true;

    try {
        const NodeCoord node{0, 0};

        uint32_t single_tile_size = 2 * 1024;

        int num_sticks = 256;
        int num_elements_in_stick = 1024;
        int stick_size = num_elements_in_stick * 2;

        int num_tiles_c = stick_size / 64;

        // In this test, we are reading in sticks, but tilizing on the fly
        // and then writing tiles back to DRAM
        int num_output_tiles = (num_sticks * num_elements_in_stick) / 1024;

        uint32_t dram_buffer_size =
            num_sticks * stick_size;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels

        distributed::DeviceLocalBufferConfig device_local_config{
            .page_size = (uint64_t)stick_size,
            .buffer_type = tt_metal::BufferType::DRAM,
        };
        distributed::ReplicatedBufferConfig buffer_config{
            .size = dram_buffer_size,
        };

        // One DRAM page per stick, for both the source and the destination.
        auto src = make_interleaved_tensor(mesh_device, buffer_config, device_local_config);
        auto dst = make_interleaved_tensor(mesh_device, buffer_config, device_local_config);

        // Both DFBs hold an entire tile row: the reader fills and the writer drains a row of sticks at a time.
        uint32_t num_input_tiles = num_tiles_c;

        KernelSpec reader_spec{
            .unique_id = READER,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_stick_layout_8bank.cpp",
            .num_threads = 1,
            .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
            .tensor_bindings = {{.tensor_parameter_name = SRC_TENSOR, .accessor_name = "src_tensor"}},
            .runtime_arg_schema = {.runtime_arg_names = {"num_sticks", "stick_size"}},
            .hw_config = make_dm_config(
                mesh_device->arch(), tt_metal::DataMovementProcessor::RISCV_1, tt_metal::NOC::RISCV_1_default),
        };

        KernelSpec writer_spec{
            .unique_id = WRITER,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_stick_layout_8bank.cpp",
            .num_threads = 1,
            .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
            .tensor_bindings = {{.tensor_parameter_name = DST_TENSOR, .accessor_name = "dst_tensor"}},
            .runtime_arg_schema = {.runtime_arg_names = {"num_sticks", "stick_size"}},
            .hw_config = make_dm_config(
                mesh_device->arch(), tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::RISCV_0_default),
        };

        KernelSpec compute_spec = make_copy_compute_spec(uint(num_output_tiles));

        WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node};
        ProgramSpec spec{
            .name = "interleaved_tilized_reader_interleaved_stick_writer",
            .kernels = {reader_spec, writer_spec, compute_spec},
            .dataflow_buffers =
                {make_dfb_spec(INPUT_DFB, num_input_tiles, single_tile_size),
                 make_dfb_spec(OUTPUT_DFB, num_input_tiles, single_tile_size)},
            .tensor_parameters =
                {
                    {.unique_id = SRC_TENSOR, .spec = src.tensor.tensor_spec()},
                    {.unique_id = DST_TENSOR, .spec = dst.tensor.tensor_spec()},
                },
            .work_units = {wu},
        };
        tt_metal::Program program = Program(*mesh_device, spec);

        ////////////////////////////////////////////////////////////////////////////
        //                      Compile Application
        ////////////////////////////////////////////////////////////////////////////

        ////////////////////////////////////////////////////////////////////////////
        //                      Execute Application
        ////////////////////////////////////////////////////////////////////////////
        std::vector<uint32_t> src_vec = create_arange_vector_of_bfloat16(dram_buffer_size, false);

        distributed::EnqueueWriteMeshBuffer(cq, src.io, src_vec, false);

        ProgramRunArgs params;
        params.kernel_run_args = {
            ProgramRunArgs::KernelRunArgs{
                .kernel = READER,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node, {{"num_sticks", (uint32_t)num_sticks}, {"stick_size", (uint32_t)stick_size}}),
            },
            ProgramRunArgs::KernelRunArgs{
                .kernel = WRITER,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node, {{"num_sticks", (uint32_t)num_sticks}, {"stick_size", (uint32_t)stick_size}}),
            },
            ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        };
        params.tensor_args = {
            {SRC_TENSOR, ProgramRunArgs::TensorArgument{src.tensor}},
            {DST_TENSOR, ProgramRunArgs::TensorArgument{dst.tensor}},
        };
        program.set_program_run_args(params);

        distributed::MeshWorkload mesh_workload;
        mesh_workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(cq, mesh_workload, false);

        std::vector<uint32_t> result_vec;
        distributed::ReadShard(cq, result_vec, dst.io, distributed::MeshCoordinate(0, 0));
        ////////////////////////////////////////////////////////////////////////////
        //                      Validation & Teardown
        ////////////////////////////////////////////////////////////////////////////

        pass &= (src_vec == result_vec);

        if (not pass) {
            std::cout << "GOLDEN" << std::endl;
            print_vec_of_uint32_as_packed_bfloat16(src_vec, num_output_tiles);

            std::cout << "RESULT" << std::endl;
            print_vec_of_uint32_as_packed_bfloat16(result_vec, num_output_tiles);
        }

    } catch (const std::exception& e) {
        pass = false;
        // Capture the exception error message
        log_error(LogTest, "{}", e.what());
        // Capture system call errors that may have returned from driver/kernel
        log_error(LogTest, "System error message: {}", std::strerror(errno));
    }

    return pass;
}

template <bool src_is_in_l1, bool dst_is_in_l1>
bool test_interleaved_l1_datacopy(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, distributed::MeshCommandQueue& cq) {
    uint num_pages = 256;
    uint num_bytes_per_page = 2048;
    uint buffer_size = num_pages * num_bytes_per_page;

    uint num_l1_banks = 128;
    uint num_dram_banks = 8;

    bool pass = true;

    const NodeCoord node{0, 0};

    // Buffers and host data

    std::vector<uint32_t> host_buffer =
        create_random_vector_of_bfloat16(buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());

    distributed::DeviceLocalBufferConfig l1_local_config{
        .page_size = num_bytes_per_page,
        .buffer_type = tt_metal::BufferType::L1,
    };
    distributed::DeviceLocalBufferConfig dram_local_config{
        .page_size = num_bytes_per_page,
        .buffer_type = tt_metal::BufferType::DRAM,
    };
    distributed::ReplicatedBufferConfig buffer_config{
        .size = buffer_size,
    };

    if constexpr (src_is_in_l1) {
        TT_FATAL(
            (buffer_size % num_l1_banks) == 0,
            "Buffer size ({}) must be divisible by number of L1 banks ({})",
            buffer_size,
            num_l1_banks);
    } else {
        TT_FATAL(
            (buffer_size % num_dram_banks) == 0,
            "Buffer size ({}) must be divisible by number of DRAM banks ({})",
            buffer_size,
            num_dram_banks);
    }

    // One page per tile, interleaved over the L1 or the DRAM banks.
    auto src = make_interleaved_tensor(mesh_device, buffer_config, src_is_in_l1 ? l1_local_config : dram_local_config);
    distributed::EnqueueWriteMeshBuffer(cq, src.io, host_buffer, false);

    auto dst = make_interleaved_tensor(mesh_device, buffer_config, dst_is_in_l1 ? l1_local_config : dram_local_config);

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out_data")},
        .tensor_bindings = {{.tensor_parameter_name = SRC_TENSOR, .accessor_name = "src_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = make_dm_config(
            mesh_device->arch(), tt_metal::DataMovementProcessor::RISCV_1, tt_metal::NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = DST_TENSOR, .accessor_name = "dst_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = make_dm_config(
            mesh_device->arch(), tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::RISCV_0_default),
    };

    KernelSpec compute_spec = make_copy_compute_spec(num_pages);

    WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "interleaved_l1_datacopy",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers =
            {make_dfb_spec(INPUT_DFB, 2, num_bytes_per_page), make_dfb_spec(OUTPUT_DFB, 2, num_bytes_per_page)},
        .tensor_parameters =
            {
                {.unique_id = SRC_TENSOR, .spec = src.tensor.tensor_spec()},
                {.unique_id = DST_TENSOR, .spec = dst.tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    tt_metal::Program program = Program(*mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_pages}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_pages}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {
        {SRC_TENSOR, ProgramRunArgs::TensorArgument{src.tensor}},
        {DST_TENSOR, ProgramRunArgs::TensorArgument{dst.tensor}},
    };
    program.set_program_run_args(params);

    std::vector<uint32_t> readback_buffer;

    distributed::MeshWorkload mesh_workload;
    mesh_workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, mesh_workload, false);

    distributed::ReadShard(cq, readback_buffer, dst.io, distributed::MeshCoordinate(0, 0));

    pass = (host_buffer == readback_buffer);

    TT_FATAL(pass, "Test failed - buffer comparison did not match");

    return pass;
}

TEST_F(UnitMeshCQSingleCardSharedFixture, WriteInterleavedSticksAndReadBack) {
    ASSERT_TRUE(test_write_interleaved_sticks_and_then_read_interleaved_sticks(
        devices_[0], devices_[0]->mesh_command_queue()));
}

TEST_F(UnitMeshCQSingleCardSharedFixture, InterleavedStickReaderSingleBankTilizedWriter) {
    ASSERT_TRUE(interleaved_stick_reader_single_bank_tilized_writer_datacopy_test(
        devices_[0], devices_[0]->mesh_command_queue()));
}

TEST_F(UnitMeshCQSingleCardSharedFixture, InterleavedTilizedReaderInterleavedStickWriter) {
    ASSERT_TRUE(interleaved_tilized_reader_interleaved_stick_writer_datacopy_test(
        devices_[0], devices_[0]->mesh_command_queue()));
}

TEST_F(UnitMeshCQSingleCardSharedFixture, InterleavedL1DatacopyL1ToL1) {
    ASSERT_TRUE(
        (test_interleaved_l1_datacopy<true, true>(devices_[0], devices_[0]->mesh_command_queue())));
}

TEST_F(UnitMeshCQSingleCardSharedFixture, InterleavedL1DatacopyDramToL1) {
    ASSERT_TRUE(
        (test_interleaved_l1_datacopy<false, true>(devices_[0], devices_[0]->mesh_command_queue())));
}

TEST_F(UnitMeshCQSingleCardSharedFixture, InterleavedL1DatacopyL1ToDram) {
    ASSERT_TRUE(
        (test_interleaved_l1_datacopy<true, false>(devices_[0], devices_[0]->mesh_command_queue())));
}

TEST_F(UnitMeshCQSingleCardSharedFixture, InterleavedL1DatacopyDramToDram) {
    ASSERT_TRUE(
        (test_interleaved_l1_datacopy<false, false>(devices_[0], devices_[0]->mesh_command_queue())));
}

}  // namespace test_interleaved_layouts_ns
