// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "mesh_dispatch_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "impl/data_format/bfloat16_utils.hpp"

namespace tt::tt_metal {

using std::vector;
using namespace tt;

namespace test_flatten {

uint32_t prod(vector<uint32_t>& shape) {
    uint32_t shape_prod = 1;

    for (uint32_t shape_i : shape) {
        shape_prod *= shape_i;
    }

    return shape_prod;
}

inline std::vector<uint32_t> gold_standard_flatten(std::vector<uint32_t> src_vec, vector<uint32_t> shape) {
    std::vector<uint32_t> expected_dst_vec;

    uint32_t num_tile_rows = shape.at(shape.size() - 2) / 32;
    uint32_t num_tile_cols = shape.at(shape.size() - 1) / 32;

    uint32_t start_dram_addr_offset_for_tensor_row = 0;

    for (int i = 0; i < num_tile_rows; i++) {
        for (uint32_t j = 0; j < 32; j++) {
            uint32_t src_addr_ = start_dram_addr_offset_for_tensor_row;
            for (uint32_t k = 0; k < num_tile_cols; k++) {
                // Copy a row
                for (uint32_t l = 0; l < 16; l++) {
                    expected_dst_vec.push_back(src_vec.at(src_addr_ + l));
                }

                // Zero padding
                for (uint32_t l = 0; l < 31 * 16; l++) {
                    expected_dst_vec.push_back(0);
                }
                src_addr_ += 32 * 16;
            }
            start_dram_addr_offset_for_tensor_row += 16;
        }
        start_dram_addr_offset_for_tensor_row += num_tile_cols * 16;
    }

    TT_FATAL(
        expected_dst_vec.size() == (num_tile_rows * 32) * (num_tile_cols * 16) * 32,
        "Unexpected dst vec size {}.",
        expected_dst_vec.size());
    return expected_dst_vec;
}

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

bool flatten(
    tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    uint32_t num_tiles_r = 5,
    uint32_t num_tiles_c = 5) {
    bool pass = true;

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    const NodeCoord node{0, 0};
    const auto arch = mesh_device->arch();

    uint32_t single_tile_size = 2 * 1024;

    uint32_t num_tiles = num_tiles_r * num_tiles_c;
    uint32_t num_bytes_per_tensor_row = num_tiles_c * 64;

    uint32_t dram_buffer_size =
        single_tile_size * num_tiles * 32;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels

    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = dram_buffer_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size};

    auto src_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t dram_buffer_src_addr = src_dram_buffer->address();
    auto dst_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t dram_buffer_dst_addr = dst_dram_buffer->address();

    const DFBSpecName INPUT_DFB{"input_dfb"};
    const DFBSpecName OUTPUT_DFB{"output_dfb"};
    const KernelSpecName FLATTEN{"flatten"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    // input DFB is larger than the output DFB, to test the backpressure from the output DFB all the way into the
    // input DFB. DFB_out size = 1 forces the serialization of packer and writer kernel, generating backpressure to
    // math kernel, input DFB and reader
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

    KernelSpec flatten_spec{
        .unique_id = FLATTEN,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/flatten.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src_addr", "src_bank_id", "num_tiles_r", "num_tiles_c", "num_bytes_per_tensor_row"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(INPUT_DFB, "in"), ProducerOf(OUTPUT_DFB, "out")},
        .compile_time_args = {{"per_core_tile_cnt", num_tiles * 32}},
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {FLATTEN, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "flatten",
        .kernels = {flatten_spec, writer_spec, compute_spec},
        .dataflow_buffers = {input_dfb_spec, output_dfb_spec},
        .work_units = {wu},
    };
    Program program(*mesh_device, spec);

    ////////////////////////////////////////////////////////////////////////////
    //                      Compile Application
    ////////////////////////////////////////////////////////////////////////////
    std::vector<uint32_t> src_vec = create_random_vector_of_bfloat16(
        dram_buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());

    std::vector<uint32_t> golden = gold_standard_flatten(src_vec, {num_tiles_r * 32, num_tiles_c * 32});

    ////////////////////////////////////////////////////////////////////////////
    //                      Execute Application
    ////////////////////////////////////////////////////////////////////////////
    fixture->WriteBuffer(mesh_device, src_dram_buffer, src_vec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = FLATTEN,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src_addr", dram_buffer_src_addr},
                 {"src_bank_id", 0u},
                 {"num_tiles_r", num_tiles_r},
                 {"num_tiles_c", num_tiles_c},
                 {"num_bytes_per_tensor_row", num_bytes_per_tensor_row}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node, {{"dst_addr", dram_buffer_dst_addr}, {"bank_id", 0u}, {"num_tiles", num_tiles * 32}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program.set_program_run_args(params);

    workload.add_program(device_range, std::move(program));
    fixture->RunProgram(mesh_device, workload);

    std::vector<uint32_t> result_vec;
    fixture->ReadBuffer(mesh_device, dst_dram_buffer, result_vec);

    ////////////////////////////////////////////////////////////////////////////
    //                      Validation & Teardown
    ////////////////////////////////////////////////////////////////////////////

    TT_FATAL(
        golden.size() == result_vec.size(),
        "Size mismatch between golden {} and result vec {}.",
        golden.size(),
        result_vec.size());
    pass &= (golden == result_vec);

    if (not pass) {
        std::cout << "GOLDEN" << std::endl;
        print_vec_of_uint32_as_packed_bfloat16(golden, num_tiles * 32);

        std::cout << "RESULT" << std::endl;
        print_vec_of_uint32_as_packed_bfloat16(result_vec, num_tiles * 32);
    }
    return pass;
}

}  // namespace test_flatten

TEST_F(MeshDispatchFixture, TensixFlatten) {
    uint32_t num_tiles_r = 2;
    uint32_t num_tiles_c = 2;
    if (!this->IsSlowDispatch()) {
        log_info(LogTest, "Flatten running with num_tiles_r=1, num_tiles_c=1");
        num_tiles_r = 1;
        num_tiles_c = 1;
    }
    for (unsigned int id = 0; id < devices_.size(); id++) {
        // TODO: #6097, fix this for fast dispatch remote device.
        if (!this->IsSlowDispatch() && id > 0) {
            continue;
        }
        ASSERT_TRUE(test_flatten::flatten(this, this->devices_.at(id), num_tiles_r, num_tiles_c));
    }
}

}  // namespace tt::tt_metal
