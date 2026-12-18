// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <array>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"
using std::vector;
using namespace tt;
using namespace tt::tt_metal;

// Named (not anonymous) so helper names cannot collide with other tests in the unity build.
namespace test_multi_core_kernel_ns {

const DFBSpecName INPUT_DFB{"input_dfb"};
const DFBSpecName OUTPUT_DFB{"output_dfb"};
const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};

using NamedRuntimeArgs = std::vector<std::pair<std::string, ArgValue>>;

// Wormhole/Blackhole pick the processor/noc through config_1xx; Quasar ignores it and only needs
// the DFB implicit sync off because the kernels use explicit reserve/push/wait/pop.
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

// Reader -> eltwise copy -> writer on every core of `all_cores`. Each core gets its own instance of the two DFBs.
Program create_program(
    distributed::MeshDevice& mesh_device, uint32_t single_tile_size, const CoreRange& all_cores, uint32_t num_tiles) {
    const auto arch = mesh_device.arch();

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

    // With ublock_size_tiles = 4 (see make_reader_args) this kernel is the Metal 2.0 equivalent of
    // reader_unary_push_4.cpp: it reserves, reads and pushes 4 tiles at a time.
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_push_n_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
        .runtime_arg_schema =
            {.runtime_arg_names = {"src_addr", "src_dram_bank_id", "num_tiles", "ublock_size_tiles", "reader_only"}},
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
        .compile_time_args = {{"per_core_tile_cnt", num_tiles}},
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = all_cores,
    };

    ProgramSpec spec{
        .name = "multi_core_kernel",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {input_dfb_spec, output_dfb_spec},
        .work_units = {wu},
    };
    return Program(mesh_device, spec);
}

// Sets the same named runtime args on every core of `core_range`.
void set_rt_args(
    ProgramRunArgs::KernelRunArgs& kernel_run_args, const CoreRange& core_range, const NamedRuntimeArgs& rt_args) {
    for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
        for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
            CoreCoord core = CoreCoord(x, y);
            for (const auto& [name, value] : rt_args) {
                kernel_run_args.runtime_arg_values[name][core] = value;
            }
        }
    }
}

NamedRuntimeArgs make_reader_args(uint32_t src_addr, uint32_t num_tiles) {
    return {
        {"src_addr", src_addr},
        {"src_dram_bank_id", 0u},
        {"num_tiles", num_tiles},
        {"ublock_size_tiles", 4u},
        {"reader_only", 0u},
    };
}

NamedRuntimeArgs make_writer_args(uint32_t dst_addr, uint32_t num_tiles) {
    return {{"dst_addr", dst_addr}, {"bank_id", 0u}, {"num_tiles", num_tiles}};
}

// Skips the calling test when the compute grid cannot hold a `needed_x` x `needed_y` core range.
#define SKIP_IF_COMPUTE_GRID_SMALLER_THAN(needed_x, needed_y)                                      \
    do {                                                                                           \
        const CoreCoord grid = this->device().compute_with_storage_grid_size();                    \
        if (grid.x < (needed_x) || grid.y < (needed_y)) {                                          \
            GTEST_SKIP() << "Needs a compute grid of at least " << (needed_x) << "x" << (needed_y) \
                         << " (the test uses a " << (needed_x) << "x" << (needed_y)                \
                         << " core range); this device has " << grid.x << "x" << grid.y << ".";    \
        }                                                                                          \
    } while (0)

TEST_F(UnitMeshFixture, MultiCoreKernelSameRuntimeArgs) {
    SKIP_IF_COMPUTE_GRID_SMALLER_THAN(3, 3);
    CoreCoord start_core = {0, 0};
    CoreCoord end_core = {2, 2};
    CoreRange all_cores(start_core, end_core);

    uint32_t single_tile_size = 2 * 1024;
    int32_t num_tiles = 2048;
    uint32_t dram_buffer_size = single_tile_size * num_tiles;
    distributed::DeviceLocalBufferConfig dram_config{.page_size = dram_buffer_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size};

    auto src_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    auto dst_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());

    Program program = create_program(this->device(), single_tile_size, all_cores, uint32_t(num_tiles));

    std::vector<uint32_t> src_vec = create_random_vector_of_bfloat16(
        src_dram_buffer->size(), 100, std::chrono::system_clock::now().time_since_epoch().count());

    slow_dispatch::WriteToBuffer(*src_dram_buffer, src_vec);

    const NamedRuntimeArgs unary_reader_args =
        make_reader_args((std::uint32_t)src_dram_buffer->address(), (std::uint32_t)num_tiles);
    const NamedRuntimeArgs unary_writer_args =
        make_writer_args((std::uint32_t)dst_dram_buffer->address(), (std::uint32_t)num_tiles);

    ProgramRunArgs::KernelRunArgs reader_run_args{.kernel = READER};
    ProgramRunArgs::KernelRunArgs writer_run_args{.kernel = WRITER};
    set_rt_args(reader_run_args, all_cores, unary_reader_args);
    set_rt_args(writer_run_args, all_cores, unary_writer_args);

    ProgramRunArgs params;
    params.kernel_run_args = {reader_run_args, writer_run_args, ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE}};
    program.set_program_run_args(params);

    LaunchProgram(this->device(), std::move(program));

    std::vector<uint32_t> result_vec;
    slow_dispatch::ReadFromBuffer(*dst_dram_buffer, result_vec);

    EXPECT_EQ(src_vec, result_vec);
}

TEST_F(UnitMeshFixture, MultiCoreKernelUniqueRuntimeArgs) {
    SKIP_IF_COMPUTE_GRID_SMALLER_THAN(2, 2);
    CoreCoord start_core = {0, 0};
    CoreCoord end_core = {1, 1};
    CoreRange start_core_range(start_core, start_core);
    CoreRange core_group({0, 1}, {1, 1});
    CoreRange single_core({1, 0}, {1, 0});
    CoreRange all_cores(start_core, end_core);
    CoreRangeSet core_blocks = CoreRangeSet(std::vector{start_core_range, single_core, core_group});

    uint32_t single_tile_size = 2 * 1024;
    int32_t num_tiles = 2048;
    uint32_t dram_buffer_size = single_tile_size * num_tiles;

    distributed::DeviceLocalBufferConfig dram_config{.page_size = dram_buffer_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size};

    auto src_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    auto dst_dram_buffer_1 = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    auto dst_dram_buffer_2 = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    auto dst_dram_buffer_3 = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());

    Program program = create_program(this->device(), single_tile_size, all_cores, uint32_t(num_tiles));

    std::vector<uint32_t> src_vec = create_random_vector_of_bfloat16(
        src_dram_buffer->size(), 100, std::chrono::system_clock::now().time_since_epoch().count());

    slow_dispatch::WriteToBuffer(*src_dram_buffer, src_vec);

    const NamedRuntimeArgs unary_reader_args =
        make_reader_args((std::uint32_t)src_dram_buffer->address(), (std::uint32_t)num_tiles);
    const NamedRuntimeArgs unary_writer_args_1 =
        make_writer_args((std::uint32_t)dst_dram_buffer_1->address(), (std::uint32_t)num_tiles);
    const NamedRuntimeArgs unary_writer_args_2 =
        make_writer_args((std::uint32_t)dst_dram_buffer_2->address(), (std::uint32_t)num_tiles);
    const NamedRuntimeArgs unary_writer_args_3 =
        make_writer_args((std::uint32_t)dst_dram_buffer_3->address(), (std::uint32_t)num_tiles);

    ProgramRunArgs::KernelRunArgs reader_run_args{.kernel = READER};
    ProgramRunArgs::KernelRunArgs writer_run_args{.kernel = WRITER};
    set_rt_args(reader_run_args, all_cores, unary_reader_args);
    int core_range_idx = 0;
    const std::array rt_args = {unary_writer_args_1, unary_writer_args_2, unary_writer_args_3};
    for (auto core_range : core_blocks.ranges()) {
        set_rt_args(writer_run_args, core_range, rt_args.at(core_range_idx++));
    }

    ProgramRunArgs params;
    params.kernel_run_args = {reader_run_args, writer_run_args, ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE}};
    program.set_program_run_args(params);

    LaunchProgram(this->device(), std::move(program));

    std::vector<uint32_t> result_vec_1;
    slow_dispatch::ReadFromBuffer(*dst_dram_buffer_1, result_vec_1);

    std::vector<uint32_t> result_vec_2;
    slow_dispatch::ReadFromBuffer(*dst_dram_buffer_2, result_vec_2);

    std::vector<uint32_t> result_vec_3;
    slow_dispatch::ReadFromBuffer(*dst_dram_buffer_3, result_vec_3);

    EXPECT_EQ(src_vec, result_vec_1);
    EXPECT_EQ(src_vec, result_vec_2);
    EXPECT_EQ(src_vec, result_vec_3);
}

}  // namespace test_multi_core_kernel_ns
