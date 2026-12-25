// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"

using namespace tt;
using namespace tt::tt_metal;

//////////////////////////////////////////////////////////////////////////////////////////
// 1. Host writes data to buffer in DRAM
// 2. dram_copy kernel on logical core {0, 0} BRISC copies data from buffer
//      in step 1. to buffer in L1 and back to another buffer in DRAM
// 4. Host reads from buffer written to in step 2.
//////////////////////////////////////////////////////////////////////////////////////////
TEST_F(UnitMeshFixture, DramLoopbackSingleCore) {
    const NodeCoord core{0, 0};

    uint32_t single_tile_size = 2 * 1024;
    uint32_t num_tiles = 50;
    uint32_t dram_buffer_size = single_tile_size * num_tiles;
    uint32_t l1_buffer_addr = 400 * 1024;

    distributed::DeviceLocalBufferConfig dram_config{.page_size = dram_buffer_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size};

    auto input_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    auto output_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    uint32_t input_dram_buffer_addr = input_dram_buffer->address();
    uint32_t output_dram_buffer_addr = output_dram_buffer->address();

    const KernelSpecName DRAM_COPY{"dram_copy"};
    KernelSpec dram_copy_spec{
        .unique_id = DRAM_COPY,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy_named_args.cpp",
        .num_threads = 1,
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"l1_buffer_addr",
                  "dram_buffer_src_addr",
                  "dram_src_bank_id",
                  "dram_buffer_dst_addr",
                  "dram_dst_bank_id",
                  "dram_buffer_size"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    },
            },
    };
    ProgramSpec spec{
        .name = "dram_loopback_single_core",
        .kernels = {dram_copy_spec},
        .work_units = {{.name = "main", .kernels = {DRAM_COPY}, .target_nodes = core}},
    };
    Program program = Program(this->device(), spec);

    // Execute
    std::vector<uint32_t> input_vec = create_random_vector_of_bfloat16(
        dram_buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());
    slow_dispatch::WriteToBuffer(*input_dram_buffer, input_vec);

    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = DRAM_COPY,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            core,
            {{"l1_buffer_addr", l1_buffer_addr},
             {"dram_buffer_src_addr", input_dram_buffer_addr},
             {"dram_src_bank_id", 0u},
             {"dram_buffer_dst_addr", output_dram_buffer_addr},
             {"dram_dst_bank_id", 0u},
             {"dram_buffer_size", dram_buffer_size}}),
    }};
    program.set_program_run_args(params);

    LaunchProgram(this->device(), std::move(program));

    std::vector<uint32_t> result_vec;
    slow_dispatch::ReadFromBuffer(*output_dram_buffer, result_vec);

    // Validation
    EXPECT_EQ(input_vec, result_vec);
}
