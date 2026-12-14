// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"
#include "tt_metal/test_utils/deprecated/tensor.hpp"
#include <tt-umd/types/core_coordinates.hpp>

using std::vector;
using namespace tt;
using namespace tt::tt_metal;

// Named (not anonymous) so helper names cannot collide with other tests in the unity build.
namespace test_matmul_single_tile_output_in_l1_ns {

// Wormhole/Blackhole pick the processor/noc through config_1xx; Quasar ignores it and only needs
// the DFB implicit sync off because the kernel uses explicit reserve/push/wait/pop.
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

TEST_F(UnitMeshFixture, MatmulSingleTileOutputInL1) {
    const NodeCoord node{0, 0};

    uint32_t single_tile_size = 2 * 1024;
    uint32_t num_tiles = 1;
    uint32_t dram_buffer_size = single_tile_size * num_tiles;

    distributed::DeviceLocalBufferConfig dram_config{.page_size = dram_buffer_size, .buffer_type = BufferType::DRAM};
    distributed::DeviceLocalBufferConfig l1_config{.page_size = dram_buffer_size, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size};

    auto src0_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    auto src1_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    auto dst_l1_buffer = distributed::MeshBuffer::create(buffer_config, l1_config, &this->device());

    auto l1_dst_noc_xy = this->device().virtual_core_from_logical_core(
        this->device().allocator()->get_logical_core_from_bank_id(0), CoreType::WORKER);

    const DFBSpecName IN0_DFB{"in0_dfb"};
    const DFBSpecName IN1_DFB{"in1_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    uint32_t num_input_tiles = 1;
    DataflowBufferSpec in0_dfb_spec{
        .unique_id = IN0_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec in1_dfb_spec{
        .unique_id = IN1_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    uint32_t num_output_tiles = 1;
    DataflowBufferSpec out_dfb_spec{
        .unique_id = OUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // Reads one block of one tile from each DRAM source (num_blocks = 1, block_tile_cnt = 1 in the Gen 1 test).
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_small_block.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(IN0_DFB, "in0"), ProducerOf(IN1_DFB, "in1")},
        .runtime_arg_schema =
            {.runtime_arg_names = {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles"}},
        .hw_config = make_dm_config(this->device().arch(), DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
    };

    // Same writer configuration as the DatacopyOutputInL1 test (the kernel uses the DFB implicit sync on Quasar).
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_1_named_args.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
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
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_dfb_named_args.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(IN0_DFB, "in0"), ConsumerOf(IN1_DFB, "in1"), ProducerOf(OUT_DFB, "out")},
        .compile_time_args =
            {{"block_tile_dim", 1u},
             {"dst_tile_rows", 1u},
             {"dst_tile_cols", 1u},
             {"block_cnt", 1u},
             {"in0_block_tile_cnt", 1u},
             {"in1_block_tile_cnt", 1u},
             {"out_block_tile_cnt", 1u}},
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "matmul_single_tile_output_in_l1",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {in0_dfb_spec, in1_dfb_spec, out_dfb_spec},
        .work_units = {wu},
    };
    Program program = Program(this->device(), spec);

    // Execute
    SHAPE shape = {1, 1, 32, 32};
    tt::deprecated::Tensor<bfloat16> tensor = tt::deprecated::initialize_tensor<bfloat16>(
        shape, tt::deprecated::Initialize::RANDOM, 0, 100, std::chrono::system_clock::now().time_since_epoch().count());
    auto activations_tile_layout =
        convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(tensor.get_values()));
    auto activations = pack_bfloat16_vec_into_uint32_vec(activations_tile_layout);
    slow_dispatch::WriteToBuffer(*src0_dram_buffer, activations);

    auto identity = create_identity_matrix(32, 32, 32);
    auto weights_tile_layout = convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(identity));
    auto weights = pack_bfloat16_vec_into_uint32_vec(weights_tile_layout);
    slow_dispatch::WriteToBuffer(*src1_dram_buffer, weights);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", static_cast<uint32_t>(src0_dram_buffer->address())},
                 {"src0_bank_id", 0u},
                 {"src1_addr", static_cast<uint32_t>(src1_dram_buffer->address())},
                 {"src1_bank_id", 0u},
                 {"num_tiles", num_tiles}}),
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
    slow_dispatch::ReadFromBuffer(*dst_l1_buffer, result_vec);

    // Validation
    auto result_bfp16 = unpack_uint32_vec_into_bfloat16_vec(result_vec);
    auto result_flat_layout = convert_layout_tile_nfaces_to_tile_swizzled(ttsl::make_const_span(result_bfp16));
    EXPECT_EQ(tensor.get_values(), result_flat_layout);
}

}  // namespace test_matmul_single_tile_output_in_l1_ns
