// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <fmt/base.h>
#include <cstdint>
#include <sys/types.h>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "device_fixture.hpp"
#include "gtest/gtest.h"
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/stimulus.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>

using std::vector;
using namespace tt::tt_metal;

namespace basic_tests::buffer::banked {

struct BankedConfig {
    static constexpr size_t tile_size = 32 * 32;
    static constexpr tt::DataFormat l1_data_format = tt::DataFormat::Float16_b;

    size_t num_tiles = 1;
    size_t size_bytes = num_tiles * tt::datum_size(l1_data_format) * tile_size;
    size_t page_size_bytes = tt::datum_size(l1_data_format) * tile_size;
    BufferType input_buffer_type = BufferType::L1;
    BufferType output_buffer_type = BufferType::L1;
    CoreCoord logical_core = CoreCoord(0, 0);

    void update_num_tiles(size_t tiles) {
        this->num_tiles = tiles;
        this->size_bytes = num_tiles * tt::datum_size(l1_data_format) * tile_size;
        this->page_size_bytes = tt::datum_size(l1_data_format) * tile_size;
    }
};

namespace local_test_functions {

// TensorSpec that describes a banked (interleaved) buffer of cfg.num_tiles pages of cfg.page_size_bytes each, so a
// Metal 2.0 tensor binding gives the kernel the same TensorAccessor the legacy TensorAccessorArgs(buffer) did.
// The element type is UINT32 only so the buffer is seen as raw page storage (one row of words per page); the
// kernels move whole pages and never interpret the elements.
TensorSpec make_banked_tensor_spec(const BankedConfig& cfg, BufferType buffer_type) {
    const uint32_t num_pages = static_cast<uint32_t>(cfg.num_tiles);
    const uint32_t page_size_words = static_cast<uint32_t>(cfg.page_size_bytes / sizeof(uint32_t));
    auto page_config = PageConfig(Layout::ROW_MAJOR);
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, buffer_type};
    auto tensor_layout = TensorLayout(DataType::UINT32, page_config, memory_config);
    return TensorSpec(Shape{num_pages, page_size_words}, tensor_layout);
}

// Wormhole/Blackhole pick the processor/noc through config_1xx; Quasar ignores it.
// explicit_dfb_sync: the kernel drives its DFBs with explicit reserve/push/wait/pop (the banked kernels), so on Quasar
// the DFB implicit sync is turned off for it. The direct kernels use the DFB-integrated NOC path on Quasar and keep
// the default (implicit sync).
DataMovementHardwareConfig make_dm_config(
    tt::ARCH arch, DataMovementProcessor processor, NOC noc, bool explicit_dfb_sync) {
    if (arch == tt::ARCH::QUASAR && explicit_dfb_sync) {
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

/// @brief Does Direct/Banked Reader --> DFB --> Direct/Banked Writer on a single core
/// @param device
/// @param test_config - Configuration of the test -- see struct
/// @return
bool reader_cb_writer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const BankedConfig& cfg,
    const bool banked_reader,
    const bool banked_writer) {
    bool pass = true;

    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    auto& cq = mesh_device->mesh_command_queue(0);
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    const tt::ARCH arch = mesh_device->arch();

    std::string reader_kernel_name;
    std::string writer_kernel_name;
    size_t input_page_size_bytes = 0;
    size_t output_page_size_bytes = 0;
    if (banked_reader) {
        reader_kernel_name = "tests/tt_metal/tt_metal/test_kernels/dataflow/banked_reader_2_0.cpp";
        input_page_size_bytes = cfg.page_size_bytes;
    } else {
        reader_kernel_name =
            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary_2_0_named_args.cpp";
        input_page_size_bytes = cfg.size_bytes;
    }

    if (banked_writer) {
        writer_kernel_name = "tests/tt_metal/tt_metal/test_kernels/dataflow/banked_writer_2_0.cpp";
        output_page_size_bytes = cfg.page_size_bytes;
    } else {
        writer_kernel_name =
            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0_named_args.cpp";
        output_page_size_bytes = cfg.size_bytes;
    }

    distributed::DeviceLocalBufferConfig in_config{
        .page_size = input_page_size_bytes, .buffer_type = cfg.input_buffer_type, .bottom_up = false};
    distributed::ReplicatedBufferConfig in_buffer_config{.size = cfg.size_bytes};

    distributed::DeviceLocalBufferConfig out_config{
        .page_size = output_page_size_bytes, .buffer_type = cfg.output_buffer_type, .bottom_up = false};
    distributed::ReplicatedBufferConfig out_buffer_config{.size = cfg.size_bytes};

    auto input_buffer = distributed::MeshBuffer::create(in_buffer_config, in_config, mesh_device.get());

    auto output_buffer = distributed::MeshBuffer::create(out_buffer_config, out_config, mesh_device.get());

    log_debug(tt::LogTest, "Input buffer: [address: {} B, size: {} B]", input_buffer->address(), input_buffer->size());
    log_debug(
        tt::LogTest, "Output buffer: [address: {} B, size: {} B]", output_buffer->address(), output_buffer->size());

    TT_FATAL(
        cfg.num_tiles * cfg.page_size_bytes == cfg.size_bytes,
        "Configuration validation failed: num_tiles ({}) * page_size_bytes ({}) must equal size_bytes ({})",
        cfg.num_tiles,
        cfg.page_size_bytes,
        cfg.size_bytes);

    // A banked kernel reaches its buffer through a tensor binding, which needs a MeshTensor: wrap the buffer that was
    // allocated above (same page size, buffer type and allocation direction as before) in one. The MeshTensor takes
    // over the MeshBuffer, so from here on the buffers are used through input_mesh_buffer / output_mesh_buffer only.
    std::optional<MeshTensor> input_tensor;
    std::optional<MeshTensor> output_tensor;
    if (banked_reader) {
        input_tensor.emplace(
            MeshTensor::from_buffer(std::move(*input_buffer), make_banked_tensor_spec(cfg, cfg.input_buffer_type)));
    }
    if (banked_writer) {
        output_tensor.emplace(
            MeshTensor::from_buffer(std::move(*output_buffer), make_banked_tensor_spec(cfg, cfg.output_buffer_type)));
    }
    const distributed::MeshBuffer& input_mesh_buffer = banked_reader ? input_tensor->mesh_buffer() : *input_buffer;
    const distributed::MeshBuffer& output_mesh_buffer = banked_writer ? output_tensor->mesh_buffer() : *output_buffer;

    const DFBSpecName DFB{"dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const TensorParamName SRC_TENSOR{"src_tensor"};
    const TensorParamName DST_TENSOR{"dst_tensor"};

    const uint32_t num_tiles = static_cast<uint32_t>(cfg.num_tiles);
    const uint32_t tile_size_bytes = static_cast<uint32_t>(cfg.page_size_bytes);

    // One-tile DFB between the reader and the writer (the legacy CircularBuffer was one page of page_size_bytes).
    DataflowBufferSpec dfb_spec{
        .unique_id = DFB,
        .entry_size = tile_size_bytes,
        .num_entries = 1,
        .data_format_metadata = cfg.l1_data_format,
    };

    bool input_is_dram = cfg.input_buffer_type == BufferType::DRAM;
    bool output_is_dram = cfg.output_buffer_type == BufferType::DRAM;
    KernelSpec::CompilerOptions::Defines reader_defines;
    reader_defines.emplace("INTERFACE_WITH_L1", std::to_string((uint32_t)(not input_is_dram)));
    KernelSpec::CompilerOptions::Defines writer_defines;
    writer_defines.emplace("INTERFACE_WITH_L1", std::to_string((uint32_t)(not output_is_dram)));

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = reader_kernel_name,
        .num_threads = 1,
        .compiler_options = {.defines = reader_defines},
        .dfb_bindings = {ProducerOf(DFB, "out")},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::NOC_0, banked_reader),
    };
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = writer_kernel_name,
        .num_threads = 1,
        .compiler_options = {.defines = writer_defines},
        .dfb_bindings = {ConsumerOf(DFB, "in")},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_1, NOC::NOC_1, banked_writer),
    };

    ProgramSpec spec;
    spec.name = "banked_reader_cb_writer";
    spec.dataflow_buffers = {dfb_spec};

    ProgramRunArgs run_args;
    ProgramRunArgs::KernelRunArgs reader_run_args{.kernel = READER};
    ProgramRunArgs::KernelRunArgs writer_run_args{.kernel = WRITER};

    if (banked_reader) {
        reader_spec.tensor_bindings.push_back(KernelSpec::TensorBinding{
            .tensor_parameter_name = SRC_TENSOR, .accessor_name = "src_tensor"});
        reader_spec.runtime_arg_schema.runtime_arg_names = {"num_tiles"};
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = SRC_TENSOR, .spec = input_tensor->tensor_spec()});
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, cfg.logical_core, {{"num_tiles", num_tiles}});
        run_args.tensor_args.emplace(SRC_TENSOR, ProgramRunArgs::TensorArgument{*input_tensor});
    } else {
        // The whole buffer is one page in bank 0; the kernel walks it one tile at a time.
        reader_spec.runtime_arg_schema.runtime_arg_names = {"src_addr", "src_bank_id", "num_tiles", "dram_page_stride"};
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            cfg.logical_core,
            {{"src_addr", static_cast<uint32_t>(input_mesh_buffer.address())},
             {"src_bank_id", 0u},
             {"num_tiles", num_tiles},
             {"dram_page_stride", tile_size_bytes}});
    }
    if (banked_writer) {
        writer_spec.tensor_bindings.push_back(KernelSpec::TensorBinding{
            .tensor_parameter_name = DST_TENSOR, .accessor_name = "dst_tensor"});
        writer_spec.runtime_arg_schema.runtime_arg_names = {"num_tiles"};
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = DST_TENSOR, .spec = output_tensor->tensor_spec()});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, cfg.logical_core, {{"num_tiles", num_tiles}});
        run_args.tensor_args.emplace(DST_TENSOR, ProgramRunArgs::TensorArgument{*output_tensor});
    } else {
        // The whole buffer is one page in bank 0; the kernel walks it one tile at a time.
        writer_spec.runtime_arg_schema.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"};
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            cfg.logical_core,
            {{"dst_addr", static_cast<uint32_t>(output_mesh_buffer.address())},
             {"dst_bank_id", 0u},
             {"num_tiles", num_tiles},
             {"dram_page_stride", tile_size_bytes}});
    }

    spec.kernels = {reader_spec, writer_spec};
    spec.work_units = {WorkUnitSpec{
        .name = "main",
        .kernels = {READER, WRITER},
        .target_nodes = cfg.logical_core,
    }};
    Program program = Program(*mesh_device, spec);

    run_args.kernel_run_args = {reader_run_args, writer_run_args};
    program.set_program_run_args(run_args);
    workload.add_program(device_range, std::move(program));

    ////////////////////////////////////////////////////////////////////////////
    //                      Compile and Execute Application
    ////////////////////////////////////////////////////////////////////////////
    auto input_packed =
        tt::test_utils::generate_uniform_random_vector<uint32_t>(0, 100, cfg.size_bytes / sizeof(uint32_t));
    slow_dispatch::WriteToBuffer(input_mesh_buffer, input_packed);

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);
    std::vector<uint32_t> reread_input_packed;
    slow_dispatch::ReadFromBuffer(input_mesh_buffer, reread_input_packed);

    std::vector<uint32_t> output_packed;
    slow_dispatch::ReadFromBuffer(output_mesh_buffer, output_packed);

    pass &= (output_packed == input_packed);

    return pass;
}

/// @brief Does Interleaved Reader --> DFB --> Datacopy --> DFB --> Interleaved Writer --> on a single core
/// @param device
/// @param test_config - Configuration of the test -- see struct
/// @return
bool reader_datacopy_writer(const std::shared_ptr<distributed::MeshDevice>& mesh_device, const BankedConfig& cfg) {
    bool pass = true;

    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    auto& cq = mesh_device->mesh_command_queue(0);
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    const tt::ARCH arch = mesh_device->arch();

    distributed::DeviceLocalBufferConfig in_config{
        .page_size = cfg.page_size_bytes, .buffer_type = cfg.input_buffer_type, .bottom_up = false};
    distributed::ReplicatedBufferConfig in_buffer_config{.size = cfg.size_bytes};

    distributed::DeviceLocalBufferConfig out_config{
        .page_size = cfg.page_size_bytes, .buffer_type = cfg.output_buffer_type, .bottom_up = false};
    distributed::ReplicatedBufferConfig out_buffer_config{.size = cfg.size_bytes};

    auto input_buffer = distributed::MeshBuffer::create(in_buffer_config, in_config, mesh_device.get());
    auto output_buffer = distributed::MeshBuffer::create(out_buffer_config, out_config, mesh_device.get());

    TT_FATAL(
        cfg.num_tiles * cfg.page_size_bytes == cfg.size_bytes,
        "Configuration validation failed: num_tiles ({}) * page_size_bytes ({}) must equal size_bytes ({})",
        cfg.num_tiles,
        cfg.page_size_bytes,
        cfg.size_bytes);

    // The banked kernels reach their buffers through tensor bindings, which need MeshTensors: wrap the buffers that
    // were allocated above (same page size, buffer type and allocation direction as before). The MeshTensors take
    // over the MeshBuffers, so from here on the buffers are used through the tensors only.
    MeshTensor input_tensor =
        MeshTensor::from_buffer(std::move(*input_buffer), make_banked_tensor_spec(cfg, cfg.input_buffer_type));
    MeshTensor output_tensor =
        MeshTensor::from_buffer(std::move(*output_buffer), make_banked_tensor_spec(cfg, cfg.output_buffer_type));

    const DFBSpecName INPUT_DFB{"input_dfb"};
    const DFBSpecName OUTPUT_DFB{"output_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName SRC_TENSOR{"src_tensor"};
    const TensorParamName DST_TENSOR{"dst_tensor"};

    const uint32_t num_tiles = static_cast<uint32_t>(cfg.num_tiles);
    const uint32_t tile_size_bytes = static_cast<uint32_t>(cfg.page_size_bytes);

    // One-tile input and output DFBs (the legacy CircularBuffers were one page of page_size_bytes each).
    DataflowBufferSpec input_dfb_spec{
        .unique_id = INPUT_DFB,
        .entry_size = tile_size_bytes,
        .num_entries = 1,
        .data_format_metadata = cfg.l1_data_format,
    };
    DataflowBufferSpec output_dfb_spec{
        .unique_id = OUTPUT_DFB,
        .entry_size = tile_size_bytes,
        .num_entries = 1,
        .data_format_metadata = cfg.l1_data_format,
    };

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/banked_reader_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
        .tensor_bindings = {{.tensor_parameter_name = SRC_TENSOR, .accessor_name = "src_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_1, NOC::RISCV_1_default, true),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/banked_writer_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = DST_TENSOR, .accessor_name = "dst_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default, true),
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(INPUT_DFB, "in"), ProducerOf(OUTPUT_DFB, "out")},
        .compile_time_args = {{"per_core_tile_cnt", num_tiles}},
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec work_unit{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = cfg.logical_core,
    };

    ProgramSpec spec{
        .name = "banked_reader_datacopy_writer",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {input_dfb_spec, output_dfb_spec},
        .tensor_parameters =
            {
                {.unique_id = SRC_TENSOR, .spec = input_tensor.tensor_spec()},
                {.unique_id = DST_TENSOR, .spec = output_tensor.tensor_spec()},
            },
        .work_units = {work_unit},
    };
    Program program = Program(*mesh_device, spec);

    ////////////////////////////////////////////////////////////////////////////
    //                      Stimulus Generation
    ////////////////////////////////////////////////////////////////////////////
    std::vector<uint32_t> input_packed = tt::test_utils::generate_packed_uniform_random_vector<uint32_t, bfloat16>(
        -1.0f, 1.0f, cfg.size_bytes / sizeof(bfloat16), std::chrono::system_clock::now().time_since_epoch().count());

    ////////////////////////////////////////////////////////////////////////////
    //                      Compile and Execute Appli   cation
    ////////////////////////////////////////////////////////////////////////////

    slow_dispatch::WriteToBuffer(input_tensor.mesh_buffer(), input_packed);

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(cfg.logical_core, {{"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(cfg.logical_core, {{"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    run_args.tensor_args = {
        {SRC_TENSOR, ProgramRunArgs::TensorArgument{input_tensor}},
        {DST_TENSOR, ProgramRunArgs::TensorArgument{output_tensor}},
    };
    program.set_program_run_args(run_args);
    workload.add_program(device_range, std::move(program));

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);
    std::vector<uint32_t> dest_buffer_data;
    slow_dispatch::ReadFromBuffer(output_tensor.mesh_buffer(), dest_buffer_data);
    pass &= input_packed == dest_buffer_data;

    return pass;
}

}  // end namespace local_test_functions

TEST_F(MeshDeviceFixture, TensixTestSingleCoreSingleTileBankedL1ReaderOnly) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, false));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedL1ReaderOnly) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        auto num_banks = device->allocator()->get_num_banks(BufferType::L1);
        TT_FATAL(num_banks % 2 == 0, "Number of banks ({}) must be even for this test", num_banks);
        size_t num_tiles = num_banks / 2;
        size_t tile_increment = num_tiles;
        uint32_t num_iterations = 3;
        uint32_t index = 0;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, false));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreSingleTileBankedDramReaderOnly) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        test_config.input_buffer_type = BufferType::DRAM;
        test_config.output_buffer_type = BufferType::DRAM;
        EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, false));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedDramReaderOnly) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        auto num_banks = device->allocator()->get_num_banks(BufferType::DRAM);
        if (num_banks < 2) {
            GTEST_SKIP() << "Needs at least 2 DRAM banks (the test starts at num_banks / 2 tiles); this device has "
                         << num_banks << ".";
        }
        size_t num_tiles = num_banks / 2;
        size_t tile_increment = num_tiles;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        test_config.input_buffer_type = BufferType::DRAM;
        test_config.output_buffer_type = BufferType::DRAM;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, false));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreSingleTileBankedL1WriterOnly) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, false, true));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedL1WriterOnly) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        auto num_banks = device->allocator()->get_num_banks(BufferType::L1);
        TT_FATAL(num_banks % 2 == 0, "Number of banks ({}) must be even for this test", num_banks);
        size_t num_tiles = num_banks / 2;
        size_t tile_increment = num_tiles;
        uint32_t num_iterations = 3;
        uint32_t index = 0;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, false, true));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreSingleTileBankedDramWriterOnly) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        test_config.input_buffer_type = BufferType::DRAM;
        test_config.output_buffer_type = BufferType::DRAM;
        EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, false, true));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedDramWriterOnly) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        auto num_banks = device->allocator()->get_num_banks(BufferType::DRAM);
        if (num_banks < 2) {
            GTEST_SKIP() << "Needs at least 2 DRAM banks (the test starts at num_banks / 2 tiles); this device has "
                         << num_banks << ".";
        }
        size_t num_tiles = num_banks / 2;
        size_t tile_increment = num_tiles;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        test_config.input_buffer_type = BufferType::DRAM;
        test_config.output_buffer_type = BufferType::DRAM;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, false, true));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreSingleTileBankedL1ReaderAndWriter) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, true));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedL1ReaderAndWriter) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        size_t num_tiles = device->allocator()->get_num_banks(BufferType::L1);
        size_t tile_increment = num_tiles / 2;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, true));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreSingleTileBankedDramReaderAndWriter) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        test_config.input_buffer_type = BufferType::DRAM;
        test_config.output_buffer_type = BufferType::DRAM;
        EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, true));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedDramReaderAndWriter) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        size_t num_tiles = device->allocator()->get_num_banks(BufferType::L1);
        TT_FATAL(num_tiles % 2 == 0, "Number of tiles ({}) must be even for this test", num_tiles);
        size_t tile_increment = num_tiles / 2;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        test_config.input_buffer_type = BufferType::DRAM;
        test_config.output_buffer_type = BufferType::DRAM;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, true));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreSingleTileBankedDramReaderAndL1Writer) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        test_config.input_buffer_type = BufferType::DRAM;
        EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, true));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedDramReaderAndL1Writer) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        test_config.input_buffer_type = BufferType::DRAM;

        size_t num_tiles = device->allocator()->get_num_banks(BufferType::L1);
        TT_FATAL(num_tiles % 2 == 0, "Number of tiles ({}) must be even for this test", num_tiles);
        size_t tile_increment = num_tiles / 2;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, true));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreSingleTileBankedL1ReaderAndDramWriter) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        test_config.output_buffer_type = BufferType::DRAM;
        EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, true));
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedL1ReaderAndDramWriter) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        test_config.output_buffer_type = BufferType::DRAM;

        size_t num_tiles = device->allocator()->get_num_banks(BufferType::L1);
        TT_FATAL(num_tiles % 2 == 0, "Number of tiles ({}) must be even for this test", num_tiles);
        size_t tile_increment = num_tiles / 2;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_cb_writer(device, test_config, true, true));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedL1ReaderDataCopyL1Writer) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        size_t num_tiles = device->allocator()->get_num_banks(BufferType::L1);
        TT_FATAL(num_tiles % 2 == 0, "Number of tiles ({}) must be even for this test", num_tiles);
        size_t tile_increment = num_tiles / 2;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        test_config.logical_core = device->allocator()->get_logical_core_from_bank_id(0);
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_datacopy_writer(device, test_config));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedDramReaderDataCopyDramWriter) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        size_t num_tiles = device->allocator()->get_num_banks(BufferType::DRAM);
        size_t tile_increment = num_tiles / 2;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        test_config.input_buffer_type = BufferType::DRAM;
        test_config.output_buffer_type = BufferType::DRAM;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_datacopy_writer(device, test_config));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedL1ReaderDataCopyDramWriter) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        size_t num_tiles = device->allocator()->get_num_banks(BufferType::L1);
        TT_FATAL(num_tiles % 2 == 0, "Number of tiles ({}) must be even for this test", num_tiles);
        size_t tile_increment = num_tiles / 2;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        test_config.logical_core = device->allocator()->get_logical_core_from_bank_id(0);
        test_config.input_buffer_type = BufferType::L1;
        test_config.output_buffer_type = BufferType::DRAM;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_datacopy_writer(device, test_config));
            num_tiles += tile_increment;
            index++;
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestSingleCoreMultiTileBankedDramReaderDataCopyL1Writer) {
    for (auto& device : this->devices_) {
        BankedConfig test_config;
        size_t num_tiles = device->allocator()->get_num_banks(BufferType::L1);
        TT_FATAL(num_tiles % 2 == 0, "Number of tiles ({}) must be even for this test", num_tiles);
        size_t tile_increment = num_tiles / 2;
        uint32_t num_iterations = 6;
        uint32_t index = 0;
        test_config.input_buffer_type = BufferType::DRAM;
        test_config.output_buffer_type = BufferType::L1;
        while (index < num_iterations) {
            test_config.update_num_tiles(num_tiles);
            EXPECT_TRUE(local_test_functions::reader_datacopy_writer(device, test_config));
            num_tiles += tile_increment;
            index++;
        }
    }
}

}  // end namespace basic_tests::buffer::banked
