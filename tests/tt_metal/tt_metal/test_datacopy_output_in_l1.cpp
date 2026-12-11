// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"

using std::vector;
using namespace tt;
using namespace tt::tt_metal;

TEST_F(UnitMeshFixture, DatacopyOutputInL1) {
    const NodeCoord node{0, 0};

    uint32_t single_tile_size = 2 * 1024;
    uint32_t num_tiles = 32;
    uint32_t buffer_size = single_tile_size * num_tiles;

    distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

    auto src_dram_buffer = distributed::MeshBuffer::create(
        buffer_config, {.page_size = buffer_size, .buffer_type = BufferType::DRAM}, &this->device());
    auto dst_l1_buffer = distributed::MeshBuffer::create(
        buffer_config, {.page_size = buffer_size, .buffer_type = BufferType::L1}, &this->device());

    auto l1_dst_noc_xy = this->device().virtual_core_from_logical_core(
        this->device().allocator()->get_logical_core_from_bank_id(0), CoreType::WORKER);

    // input DFB is larger than the output DFB, to test the backpressure from the output DFB all the way into the
    // input DFB. DFB_out size = 1 forces the serialization of packer and writer kernel, generating backpressure to
    // math kernel, input DFB and reader
    const DFBSpecName INPUT_DFB{"input_dfb"};
    const DFBSpecName OUTPUT_DFB{"output_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    uint32_t num_input_tiles = 8;
    DataflowBufferSpec input_dfb_spec{
        .unique_id = INPUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    uint32_t num_output_tiles = 1;
    DataflowBufferSpec output_dfb_spec{
        .unique_id = OUTPUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // The reader reserves and pushes ublocks of 4 tiles into the 8-entry input DFB (as the Gen 1
    // reader_unary_push_4.cpp did), so the multi-tile push / wrap / backpressure path is exercised.
    // The kernel uses the explicit reserve_back/push_back API, so on Quasar it opts out of DFB implicit sync;
    // Wormhole/Blackhole pick the processor/noc through config_1xx.
    constexpr uint32_t reader_ublock_size_tiles = 4;
    DataMovementHardwareConfig reader_hw_config;
    if (this->device().arch() == tt::ARCH::QUASAR) {
        reader_hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    } else {
        reader_hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = DataMovementProcessor::RISCV_1,
                    .noc = NOC::RISCV_1_default,
                },
        };
    }
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_push_n_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
        .runtime_arg_schema =
            {.runtime_arg_names = {"src_addr", "src_dram_bank_id", "num_tiles", "ublock_size_tiles", "reader_only"}},
        .hw_config = reader_hw_config,
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_1_named_args.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_x", "dst_y", "num_tiles"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    },
            },
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(INPUT_DFB, "in"), ProducerOf(OUTPUT_DFB, "out")},
        .compile_time_args = {{"per_core_tile_cnt", num_tiles}},
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "datacopy_output_in_l1",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {input_dfb_spec, output_dfb_spec},
        .work_units = {wu},
    };
    Program program = Program(this->device(), spec);

    // Execute
    std::vector<uint32_t> src_vec =
        create_random_vector_of_bfloat16(buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());
    auto& cq = this->device().mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, src_dram_buffer, src_vec, /*blocking=*/true);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src_addr", static_cast<uint32_t>(src_dram_buffer->address())},
                 {"src_dram_bank_id", 0u},
                 {"num_tiles", num_tiles},
                 {"ublock_size_tiles", reader_ublock_size_tiles},
                 {"reader_only", 0u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<uint32_t>(dst_l1_buffer->address())},
                 {"dst_x", static_cast<uint32_t>(l1_dst_noc_xy.x)},
                 {"dst_y", static_cast<uint32_t>(l1_dst_noc_xy.y)},
                 {"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program.set_program_run_args(params);

    LaunchProgram(this->device(), std::move(program));

    std::vector<uint32_t> result_vec;
    distributed::EnqueueReadMeshBuffer(cq, result_vec, dst_l1_buffer, /*blocking=*/true);

    // Validation
    EXPECT_EQ(src_vec, result_vec);
}
