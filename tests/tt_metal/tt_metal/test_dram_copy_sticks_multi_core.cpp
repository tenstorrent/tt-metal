// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <chrono>
#include <cerrno>
#include <fmt/base.h>
#include <cstdlib>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <unordered_map>
#include <variant>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/span.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"

//////////////////////////////////////////////////////////////////////////////////////////
// TODO: explain what test does
//////////////////////////////////////////////////////////////////////////////////////////
using namespace tt;
using namespace tt::tt_metal;

namespace unary_datacopy {
// #include "hlks/eltwise_copy.cpp"
//  FIXME:copy pasted the args here from the kernel file,  we could refactor the HLK file
struct hlk_args_t {
    std::int32_t per_core_tile_cnt;
};
}  // namespace unary_datacopy

TEST_F(UnitMeshFixture, DramCopySticksMultiCore) {
    {
        const CoreCoord grid = this->device().compute_with_storage_grid_size();
        if (grid.x < 2 || grid.y < 2) {
            GTEST_SKIP() << "Needs a compute grid of at least 2x2 (the test uses a 2x2 core range); this device has "
                         << grid.x << "x" << grid.y << ".";
        }
    }
    bool pass = true;

    try {
        auto num_cores_c = 2;
        auto num_cores_r = 2;
        CoreCoord start_core = {0, 0};
        CoreCoord end_core = {(std::size_t)start_core.x + num_cores_c - 1, (std::size_t)start_core.y + num_cores_r - 1};
        NodeRange all_cores(start_core, end_core);

        int num_sticks = 4;
        int num_elements_in_stick = 512;
        int stick_size = num_elements_in_stick * 2;
        uint32_t dram_buffer_size =
            num_sticks * stick_size;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
        auto src_dram_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = dram_buffer_size},
            {.page_size = dram_buffer_size, .buffer_type = BufferType::DRAM},
            &this->device());
        uint32_t dram_buffer_src_addr = src_dram_buffer->address();

        ASSERT_EQ(src_dram_buffer->size() % (num_cores_r * num_cores_c), 0)
            << "DRAM buffer size must be divisible by number of cores";
        uint32_t per_core_l1_size = src_dram_buffer->size() / (num_cores_r * num_cores_c);
        std::unordered_map<CoreCoord, uint32_t> core_to_l1_addr;
        for (int i = start_core.y; i < start_core.y + num_cores_r; i++) {
            for (int j = start_core.x; j < start_core.x + num_cores_c; j++) {
                CoreCoord core = {(std::size_t)j, (std::size_t)i};
                auto l1_b0 = distributed::MeshBuffer::create(
                    distributed::ReplicatedBufferConfig{.size = per_core_l1_size},
                    {.page_size = per_core_l1_size, .buffer_type = BufferType::L1},
                    &this->device());
                core_to_l1_addr[core] = l1_b0->address();
            }
        }
        const KernelSpecName UNARY_READER{"unary_reader"};
        KernelSpec unary_reader_spec{
            .unique_id = UNARY_READER,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy_sticks.cpp",
            .num_threads = 1,
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"l1_buffer_addr", "dram_buffer_src_addr", "bank_id", "num_sticks", "stick_size"}},
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = tt_metal::DataMovementProcessor::RISCV_1,
                            .noc = tt_metal::NOC::RISCV_1_default,
                        },
                },
        };
        ProgramSpec spec{
            .name = "dram_copy_sticks_multi_core",
            .kernels = {unary_reader_spec},
            .work_units = {{.name = "main", .kernels = {UNARY_READER}, .target_nodes = all_cores}},
        };
        tt_metal::Program program = Program(this->device(), spec);

        ////////////////////////////////////////////////////////////////////////////
        //                      Compile Application
        ////////////////////////////////////////////////////////////////////////////

        ////////////////////////////////////////////////////////////////////////////
        //                      Execute Application
        ////////////////////////////////////////////////////////////////////////////
        std::vector<uint32_t> src_vec = create_random_vector_of_bfloat16(
            dram_buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());
        slow_dispatch::WriteToBuffer(*src_dram_buffer, src_vec);

        std::cout << "Num cores " << num_cores_r * num_cores_c << std::endl;
        uint32_t core_index = 0;
        ProgramRunArgs::KernelRunArgs reader_run_args{.kernel = UNARY_READER};
        for (int i = start_core.y; i < start_core.y + num_cores_r; i++) {
            for (int j = start_core.x; j < start_core.x + num_cores_c; j++) {
                CoreCoord core = {(std::size_t)j, (std::size_t)i};
                AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values,
                    core,
                    {{"l1_buffer_addr", core_to_l1_addr.at(core)},
                     {"dram_buffer_src_addr", dram_buffer_src_addr + (core_index * stick_size)},
                     {"bank_id", 0u},
                     {"num_sticks", (std::uint32_t)1},
                     {"stick_size", (std::uint32_t)stick_size}});
                core_index++;
            }
        }
        ProgramRunArgs params;
        params.kernel_run_args = {reader_run_args};
        program.set_program_run_args(params);

        LaunchProgram(this->device(), std::move(program));
        // std::vector<uint32_t> result_vec;
        // slow_dispatch::ReadFromBuffer(*dst_dram_buffer, result_vec);
        ////////////////////////////////////////////////////////////////////////////
        //                      Validation & Teardown
        ////////////////////////////////////////////////////////////////////////////

        // pass &= (src_vec == result_vec);

    } catch (const std::exception& e) {
        pass = false;
        // Capture the exception error message
        log_error(LogTest, "{}", e.what());
        // Capture system call errors that may have returned from driver/kernel
        log_error(LogTest, "System error message: {}", std::strerror(errno));
    }

    ASSERT_TRUE(pass);
}
