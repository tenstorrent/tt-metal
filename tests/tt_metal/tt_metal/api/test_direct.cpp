// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <gtest/gtest.h>
#include <cstdint>
#include <sys/types.h>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/workload/specification/compute_hardware_config.hpp>
#include "tt_metal/test_utils/df/float32.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"

using std::vector;
using namespace tt;
using namespace tt::test_utils;
using namespace tt::test_utils::df;
using namespace tt::tt_metal;

namespace unit_tests::dram::direct {
/// @brief Does Dram --> Reader --> L1 on a single core
/// @param device
/// @param test_config - Configuration of the test -- see struct
/// @return
bool reader_only(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const size_t& byte_size,
    const size_t& l1_byte_address,
    const CoreCoord& reader_core) {
    bool pass = true;
    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;

    auto input_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = byte_size},
        {.page_size = byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());
    uint32_t dram_byte_address = input_dram_buffer->address();
    // TODO (abhullar): Use L1 buffer after bug with L1 banking and writing to < 1 MB is fixed.
    //                  Try this after KM uplifts TLB setup
    // auto l1_buffer =
    //     CreateBuffer(device, byte_size, l1_byte_address, byte_size, tt_metal::BufferType::L1);

    const KernelSpecName kernel_name{"direct_reader"};
    KernelSpec kernel_spec{
        .unique_id = kernel_name,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_dram_to_l1.cpp",
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"dram_buffer_src_addr_base",
                  "src_dram_bank_id",
                  "l1_buffer_dst_addr_base",
                  "dram_buffer_size"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default}},
    };
    WorkUnitSpec work_unit{
        .name = "direct_reader_wu",
        .kernels = {kernel_name},
        .target_nodes = reader_core,
    };
    ProgramSpec spec{
        .name = "direct_reader",
        .kernels = {kernel_spec},
        .work_units = {work_unit},
    };
    Program program = Program(*mesh_device, spec);

    ////////////////////////////////////////////////////////////////////////////
    //                      Compile and Execute Application
    ////////////////////////////////////////////////////////////////////////////

    auto inputs = generate_uniform_random_vector<uint32_t>(0, 100, byte_size / sizeof(uint32_t));
    slow_dispatch::WriteToBuffer(*input_dram_buffer, inputs);

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = kernel_name,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            reader_core,
            {{"dram_buffer_src_addr_base", static_cast<uint32_t>(dram_byte_address)},
             {"src_dram_bank_id", 0u},
             {"l1_buffer_dst_addr_base", static_cast<uint32_t>(l1_byte_address)},
             {"dram_buffer_size", static_cast<uint32_t>(byte_size)}}),
    }};
    program.set_program_run_args(run_args);
    workload.add_program(device_range, std::move(program));

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> dest_core_data;
    // tt_metal::detail::ReadFromBuffer(l1_buffer, dest_core_data);
    slow_dispatch::ReadFromL1(*mesh_device, reader_core, l1_byte_address, byte_size, dest_core_data);
    pass &= (dest_core_data == inputs);
    if (not pass) {
        std::cout << "Mismatch at Core: " << reader_core.str() << std::endl;
    }
    return pass;
}

/// @brief Does L1 --> Writer --> Dram on a single core
/// @param device
/// @param test_config - Configuration of the test -- see struct
/// @return
bool writer_only(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const size_t& byte_size,
    const size_t& l1_byte_address,
    const CoreCoord& writer_core) {
    bool pass = true;
    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;

    auto output_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = byte_size},
        {.page_size = byte_size, .buffer_type = tt_metal::BufferType::DRAM},
        mesh_device.get());
    uint32_t dram_byte_address = output_dram_buffer->address();
    // TODO (abhullar): Use L1 buffer after bug with L1 banking and writing to < 1 MB is fixed.
    //                  Try this after KM uplifts TLB setup
    // auto l1_buffer =
    //     CreateBuffer(device, byte_size, l1_byte_address, byte_size, tt_metal::BufferType::L1);

    const KernelSpecName kernel_name{"direct_writer"};
    KernelSpec kernel_spec{
        .unique_id = kernel_name,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_l1_to_dram.cpp",
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"dram_buffer_dst_addr_base",
                  "dram_bank_id",
                  "l1_buffer_src_addr_base",
                  "dram_buffer_size"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default}},
    };
    WorkUnitSpec work_unit{
        .name = "direct_writer_wu",
        .kernels = {kernel_name},
        .target_nodes = writer_core,
    };
    ProgramSpec spec{
        .name = "direct_writer",
        .kernels = {kernel_spec},
        .work_units = {work_unit},
    };
    Program program = Program(*mesh_device, spec);

    ////////////////////////////////////////////////////////////////////////////
    //                      Compile and Execute Application
    ////////////////////////////////////////////////////////////////////////////

    auto inputs = generate_uniform_random_vector<uint32_t>(0, 100, byte_size / sizeof(uint32_t));
    slow_dispatch::WriteToL1(*mesh_device, writer_core, l1_byte_address, inputs);
    // tt_metal::detail::WriteToBuffer(l1_buffer, inputs);

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = kernel_name,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            writer_core,
            {{"dram_buffer_dst_addr_base", static_cast<uint32_t>(dram_byte_address)},
             {"dram_bank_id", 0u},
             {"l1_buffer_src_addr_base", static_cast<uint32_t>(l1_byte_address)},
             {"dram_buffer_size", static_cast<uint32_t>(byte_size)}}),
    }};
    program.set_program_run_args(run_args);
    workload.add_program(device_range, std::move(program));

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> dest_buffer_data;
    slow_dispatch::ReadFromBuffer(*output_dram_buffer, dest_buffer_data);
    pass &= (dest_buffer_data == inputs);
    if (not pass) {
        std::cout << "Mismatch at Core: " << writer_core.str() << std::endl;
    }
    return pass;
}

struct ReaderWriterConfig {
    size_t num_tiles = 0;
    size_t tile_byte_size = 0;
    tt::DataFormat l1_data_format = tt::DataFormat::Invalid;
    NodeCoord node;
};
/// @brief Does Dram --> Reader --> DFB --> Writer --> Dram on a single core.
/// Uses the Metal 2.0 host API on every arch; on WH/BH the DM kernels pin
/// processor/NOC via config_1xx.
/// @param device
/// @param test_config - Configuration of the test -- see struct
/// @return
bool reader_writer(const std::shared_ptr<distributed::MeshDevice>& mesh_device, const ReaderWriterConfig& test_config) {
    const size_t byte_size = test_config.num_tiles * test_config.tile_byte_size;

    distributed::DeviceLocalBufferConfig local_config{
        .page_size = byte_size, .buffer_type = tt_metal::BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config{.size = byte_size};
    auto input_dram_buffer = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
    uint32_t input_dram_byte_address = input_dram_buffer->address();
    auto output_dram_buffer = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
    uint32_t output_dram_byte_address = output_dram_buffer->address();

    std::vector<uint32_t> inputs = generate_packed_uniform_random_vector<uint32_t, bfloat16>(
        -1.0f, 1.0f, byte_size / sizeof(bfloat16), std::chrono::system_clock::now().time_since_epoch().count());
    slow_dispatch::WriteToBuffer(*input_dram_buffer, inputs);

    // DRAM buffer is configured with page_size = byte_size (whole buffer),
    // so aligned_page_size() returns the whole-buffer stride, not per-tile.
    // Derive the per-tile DRAM stride directly from byte_size / num_tiles.
    const uint32_t per_tile_stride = static_cast<uint32_t>(byte_size / test_config.num_tiles);

    const bool is_quasar = mesh_device->arch() == ARCH::QUASAR;
    // On Quasar we can split work across two DM threads when num_tiles > 1;
    // WH/BH gen1 has one DM thread per processor, so the kernel only runs on
    // a single thread there.
    if (is_quasar && test_config.num_tiles > 1) {
        TT_FATAL(test_config.num_tiles % 2 == 0, "Number of tiles must be divisible by 2");
    }
    const uint32_t num_threads = (is_quasar && test_config.num_tiles > 1) ? 2u : 1u;
    const uint32_t num_tiles_per_thread = test_config.num_tiles / num_threads;

    const DFBSpecName L1_DFB{"l1_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};

    DataflowBufferSpec l1_dfb_spec{
        .unique_id = L1_DFB,
        .entry_size = static_cast<uint32_t>(test_config.tile_byte_size),
        .num_entries = static_cast<uint32_t>(test_config.num_tiles),
        .data_format_metadata = test_config.l1_data_format,
    };

    // DM configs are chosen per arch; WH/BH pins processor/NOC via config_1xx.
    DataMovementHardwareConfig reader_dm_cfg;
    DataMovementHardwareConfig writer_dm_cfg;
    if (is_quasar) {
        reader_dm_cfg = DataMovementHardwareConfig{};
        writer_dm_cfg = DataMovementHardwareConfig{};
    } else {
        reader_dm_cfg = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = tt_metal::NOC::RISCV_1_default,
                },
        };
        writer_dm_cfg = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt_metal::NOC::RISCV_0_default,
                },
        };
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary_2_0.cpp",
        .num_threads = num_threads,
        .dfb_bindings = {ProducerOf(L1_DFB, "out")},
        .runtime_arg_schema = {.runtime_arg_names = {"src_addr", "src_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = reader_dm_cfg,
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
        .num_threads = num_threads,
        .dfb_bindings = {ConsumerOf(L1_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = writer_dm_cfg,
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER},
        .target_nodes = test_config.node,
    };

    ProgramSpec spec{
        .name = "reader_writer",
        .kernels = {reader_spec, writer_spec},
        .dataflow_buffers = {l1_dfb_spec},
        .work_units = {wu},
    };

    Program program(*mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                test_config.node,
                {{"src_addr", input_dram_byte_address},
                 {"src_bank_id", 0u},
                 {"num_tiles", num_tiles_per_thread},
                 {"dram_page_stride", per_tile_stride}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                test_config.node,
                {{"dst_addr", output_dram_byte_address},
                 {"dst_bank_id", 0u},
                 {"num_tiles", num_tiles_per_thread},
                 {"dram_page_stride", per_tile_stride}}),
        },
    };
    program.set_program_run_args(params);

    LaunchProgram(*mesh_device, std::move(program));

    std::vector<uint32_t> dest_buffer_data;
    slow_dispatch::ReadFromBuffer(*output_dram_buffer, dest_buffer_data);
    return inputs == dest_buffer_data;
}
struct ReaderDatacopyWriterConfig {
    size_t num_tiles = 0;
    size_t tile_byte_size = 0;
    tt::DataFormat l1_input_data_format = tt::DataFormat::Invalid;
    tt::DataFormat l1_output_data_format = tt::DataFormat::Invalid;
    NodeCoord node;
    bool dst_full_sync_en = false;
};

// Shared host-side state for reader_datacopy_writer: DRAM buffers, sizing,
// generated input data (already written to input DRAM), and the per-tile DRAM
// stride used when wiring reader/writer runtime args.
struct ReaderDatacopyWriterContext {
    std::shared_ptr<distributed::MeshBuffer> input_dram_buffer;
    std::shared_ptr<distributed::MeshBuffer> output_dram_buffer;
    uint32_t input_dram_byte_address = 0;
    uint32_t output_dram_byte_address = 0;
    size_t byte_size = 0;
    uint32_t per_tile_stride = 0;
    std::vector<uint32_t> inputs;
};

static ReaderDatacopyWriterContext setup_reader_datacopy_writer_context(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const ReaderDatacopyWriterConfig& test_config) {
    ReaderDatacopyWriterContext ctx;
    ctx.byte_size = test_config.num_tiles * test_config.tile_byte_size;

    distributed::DeviceLocalBufferConfig local_config{
        .page_size = ctx.byte_size, .buffer_type = tt_metal::BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config{.size = ctx.byte_size};
    ctx.input_dram_buffer = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
    ctx.input_dram_byte_address = ctx.input_dram_buffer->address();
    ctx.output_dram_buffer = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
    ctx.output_dram_byte_address = ctx.output_dram_buffer->address();

    log_info(tt::LogTest, "Input DRAM byte address: {}", ctx.input_dram_byte_address);
    log_info(tt::LogTest, "Output DRAM byte address: {}", ctx.output_dram_byte_address);

    ctx.inputs = generate_packed_uniform_random_vector<uint32_t, bfloat16>(
        -1.0f, 1.0f, ctx.byte_size / sizeof(bfloat16), std::chrono::system_clock::now().time_since_epoch().count());
    slow_dispatch::WriteToBuffer(*ctx.input_dram_buffer, ctx.inputs);

    // DRAM buffer uses page_size = byte_size (whole-buffer), so derive the
    // per-tile DRAM stride directly from byte_size / num_tiles.
    ctx.per_tile_stride = static_cast<uint32_t>(ctx.byte_size / test_config.num_tiles);

    return ctx;
}

static bool verify_reader_datacopy_writer_output(const ReaderDatacopyWriterContext& ctx) {
    std::vector<uint32_t> dest_buffer_data;
    slow_dispatch::ReadFromBuffer(*ctx.output_dram_buffer, dest_buffer_data);
    return ctx.inputs == dest_buffer_data;
}

/// @brief Does Dram --> Reader --> CB --> Datacopy --> CB --> Writer --> Dram on a single core.
/// Uses the Metal 2.0 host API on every arch; on WH/BH the DM kernels pin
/// processor/NOC via config_1xx.
/// @param device
/// @param test_config - Configuration of the test -- see struct
/// @return
bool reader_datacopy_writer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const ReaderDatacopyWriterConfig& test_config) {
    auto ctx = setup_reader_datacopy_writer_context(mesh_device, test_config);

    const bool is_quasar = mesh_device->arch() == ARCH::QUASAR;
    // On Quasar we can split work across two DM threads when num_tiles > 1;
    // WH/BH gen1 has one DM thread per processor, so the kernel only runs on
    // a single thread there.
    if (is_quasar && test_config.num_tiles > 1) {
        TT_FATAL(test_config.num_tiles % 2 == 0, "Number of tiles must be divisible by 2");
    }
    const uint32_t num_threads = (is_quasar && test_config.num_tiles > 1) ? 2u : 1u;
    const uint32_t per_core_tile_cnt = test_config.num_tiles / num_threads;
    const uint32_t num_tiles_per_thread = test_config.num_tiles / num_threads;

    const DFBSpecName INPUT_DFB{"input_dfb"};
    const DFBSpecName OUTPUT_DFB{"output_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    // Implicit sync is enabled by default for both DFBs (no DM kernel opts out
    // via DataMovement2XXConfig::disable_dfb_implicit_sync_for). The program-level
    // reservation flag set below is independent of per-DFB sync mode.
    DataflowBufferSpec input_dfb_spec{
        .unique_id = INPUT_DFB,
        .entry_size = static_cast<uint32_t>(test_config.tile_byte_size),
        .num_entries = static_cast<uint32_t>(test_config.num_tiles),
        .data_format_metadata = test_config.l1_input_data_format,
    };
    DataflowBufferSpec output_dfb_spec{
        .unique_id = OUTPUT_DFB,
        .entry_size = static_cast<uint32_t>(test_config.tile_byte_size),
        .num_entries = static_cast<uint32_t>(test_config.num_tiles),
        .data_format_metadata = test_config.l1_output_data_format,
    };

    // DM configs are chosen per arch; WH/BH pins processor/NOC via config_1xx.
    DataMovementHardwareConfig reader_dm_cfg;
    DataMovementHardwareConfig writer_dm_cfg;
    if (is_quasar) {
        reader_dm_cfg = DataMovementHardwareConfig{};
        writer_dm_cfg = DataMovementHardwareConfig{};
    } else {
        reader_dm_cfg = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = tt_metal::NOC::RISCV_1_default,
                },
        };
        writer_dm_cfg = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt_metal::NOC::RISCV_0_default,
                },
        };
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary_2_0.cpp",
        .num_threads = num_threads,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
        .runtime_arg_schema = {.runtime_arg_names = {"src_addr", "src_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = reader_dm_cfg,
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
        .num_threads = num_threads,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = writer_dm_cfg,
    };

    // 32-bit input formats require 32-bit dest mode; otherwise the unpacker
    // would write 32-bit data into a 16-bit dest. Derived, not user-supplied.
    const bool fp32_dest_acc_en = (test_config.l1_input_data_format == tt::DataFormat::Float32) ||
                                  (test_config.l1_input_data_format == tt::DataFormat::Int32) ||
                                  (test_config.l1_input_data_format == tt::DataFormat::UInt32);
    ComputeHardwareConfig compute_hw_config;
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes{};
    if (fp32_dest_acc_en) {
        unpack_modes = {{INPUT_DFB, tt::tt_metal::UnpackMode::UnpackToDest}};
    }
    compute_hw_config = ComputeHardwareConfig{
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !test_config.dst_full_sync_en,
        .unpack_modes = unpack_modes,
    };
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
        .num_threads = num_threads,
        .dfb_bindings =
            {{
                 .dfb_spec_name = INPUT_DFB,
                 .accessor_name = "in",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUTPUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .compile_time_args = {{"per_core_tile_cnt", per_core_tile_cnt}},
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = test_config.node,
    };

    ProgramSpec spec{
        .name = "reader_datacopy_writer",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {input_dfb_spec, output_dfb_spec},
        .work_units = {wu},
    };

    distributed::MeshWorkload workload(*mesh_device, spec);
    Program& program = workload.get_programs().begin()->second;

    log_info(tt::LogTest, "Num tiles per thread: {}", num_tiles_per_thread);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                test_config.node,
                {{"src_addr", ctx.input_dram_byte_address},
                 {"src_bank_id", 0u},
                 {"num_tiles", num_tiles_per_thread},
                 {"dram_page_stride", ctx.per_tile_stride}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                test_config.node,
                {{"dst_addr", ctx.output_dram_byte_address},
                 {"dst_bank_id", 0u},
                 {"num_tiles", num_tiles_per_thread},
                 {"dram_page_stride", ctx.per_tile_stride}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program.set_program_run_args(params);

    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, /*blocking=*/true);

    return verify_reader_datacopy_writer_output(ctx);
}
}  // namespace unit_tests::dram::direct

namespace tt::tt_metal {

TEST_F(MeshDeviceFixture, TensixSingleCoreDirectDramReaderOnly) {
    for (auto& device : this->devices_) {
        uint32_t l1_unreserved_base = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        ASSERT_TRUE(unit_tests::dram::direct::reader_only(device, 1 * 1024, l1_unreserved_base, CoreCoord(0, 0)));
        ASSERT_TRUE(unit_tests::dram::direct::reader_only(device, 2 * 1024, l1_unreserved_base, CoreCoord(0, 0)));
        ASSERT_TRUE(unit_tests::dram::direct::reader_only(device, 16 * 1024, l1_unreserved_base, CoreCoord(0, 0)));
    }
}
TEST_F(MeshDeviceFixture, TensixSingleCoreDirectDramWriterOnly) {
    for (auto& device : this->devices_) {
        uint32_t l1_unreserved_base = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        ASSERT_TRUE(unit_tests::dram::direct::writer_only(device, 1 * 1024, l1_unreserved_base, CoreCoord(0, 0)));
        ASSERT_TRUE(unit_tests::dram::direct::writer_only(device, 2 * 1024, l1_unreserved_base, CoreCoord(0, 0)));
        ASSERT_TRUE(unit_tests::dram::direct::writer_only(device, 16 * 1024, l1_unreserved_base, CoreCoord(0, 0)));
    }
}
TEST_F(MeshDeviceFixture, TensixSingleCoreDirectDramReaderWriter) {
    unit_tests::dram::direct::ReaderWriterConfig test_config = {
        .num_tiles = 1,
        .tile_byte_size = 2 * 32 * 32,
        .l1_data_format = tt::DataFormat::Float16_b,
        .node = NodeCoord(0, 0)};
    for (auto& device : this->devices_) {
        test_config.num_tiles = 1;
        ASSERT_TRUE(unit_tests::dram::direct::reader_writer(device, test_config));
        test_config.num_tiles = 4;
        ASSERT_TRUE(unit_tests::dram::direct::reader_writer(device, test_config));
        test_config.num_tiles = 8;
        ASSERT_TRUE(unit_tests::dram::direct::reader_writer(device, test_config));
    }
}
TEST_F(AnyDispatchMeshDeviceFixture, TensixSingleCoreDirectDramReaderDatacopyWriter) {
    unit_tests::dram::direct::ReaderDatacopyWriterConfig test_config = {
        .num_tiles = 1,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .node = NodeCoord(0, 0)};
    for (auto& device : this->devices_) {
        if (device->arch() != ARCH::QUASAR) {  // Remove when we can run back to back tests on Quasar VCS (on CI)
            test_config.num_tiles = 1;
            ASSERT_TRUE(unit_tests::dram::direct::reader_datacopy_writer(device, test_config));
            test_config.num_tiles = 4;
            ASSERT_TRUE(unit_tests::dram::direct::reader_datacopy_writer(device, test_config));
        }
        test_config.num_tiles = 8;
        ASSERT_TRUE(unit_tests::dram::direct::reader_datacopy_writer(device, test_config));
    }
}

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarDatacopyToDestWriter) {
    // Int32/Float32 x SyncFull/SyncHalf
    for (const tt::DataFormat data_format : {tt::DataFormat::Int32, tt::DataFormat::Float32}) {
        for (const bool dst_full_sync_en : {true, false}) {
            SCOPED_TRACE(
                std::string(data_format == tt::DataFormat::Int32 ? "Int32" : "Float32") +
                (dst_full_sync_en ? " SyncFull" : " SyncHalf"));
            unit_tests::dram::direct::ReaderDatacopyWriterConfig test_config = {
                .num_tiles = 4,
                .tile_byte_size = sizeof(uint32_t) * constants::TILE_HEIGHT * constants::TILE_WIDTH,
                .l1_input_data_format = data_format,
                .l1_output_data_format = data_format,
                .node = NodeCoord(0, 0),
                .dst_full_sync_en = dst_full_sync_en};
            for (auto& device : this->devices_) {
                EXPECT_TRUE(unit_tests::dram::direct::reader_datacopy_writer(device, test_config));
            }
        }
    }
}

}  // namespace tt::tt_metal
