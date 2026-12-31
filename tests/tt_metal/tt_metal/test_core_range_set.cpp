// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <array>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "impl/buffers/circular_buffer.hpp"
#include "impl/buffers/semaphore.hpp"
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

// Access to internal API: ProgramImpl::get_sem_base_addr, get_sem_size, num_kernels, get_kernel
#include "impl/program/program_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/context/metal_context.hpp"

using std::vector;
using namespace tt;
using namespace tt::tt_metal;

namespace test_core_range_set_ns {

const char* const kComputeTileCountArg = "per_core_tile_cnt";

void check_program_is_mapped_to_correct_cores(
    const Program& program, const CoreRangeSet& core_range_set, uint32_t compute_tile_count, size_t num_dfbs) {
    for (auto core_range : core_range_set.ranges()) {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                auto logical_core = CoreCoord{x, y};
                for (size_t kernel_id = 0; kernel_id < program.impl().num_kernels(); kernel_id++) {
                    auto kernel = program.impl().get_kernel(kernel_id);
                    TT_FATAL(kernel->is_on_logical_core(logical_core), "Error");
                    if (kernel->get_kernel_processor_class() == HalProcessorClassType::COMPUTE) {
                        // The compile-time arguments of a Metal 2.0 kernel are named.
                        auto kernel_compile_time_args = kernel->named_compile_time_args();
                        TT_FATAL(kernel_compile_time_args.contains(kComputeTileCountArg), "Error");
                        TT_FATAL(kernel_compile_time_args.at(kComputeTileCountArg) == compute_tile_count, "Error");
                    }
                }
                // Every dataflow buffer of the program is on every core of the core range set.
                TT_FATAL(program.impl().dataflow_buffers_on_core(logical_core).size() == num_dfbs, "Error");
                for (const auto& semaphore : program.impl().semaphores()) {
                    TT_FATAL(semaphore.initialized_on_logical_core(logical_core), "Error");
                }
            }
        }
    }
}

void check_semaphores_are_initialized(
    distributed::MeshDevice& unit_mesh,
    Program& program,
    const CoreRangeSet& core_range_set,
    const std::vector<uint32_t>& golden_sem_values) {
    for (auto core_range : core_range_set.ranges()) {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                auto logical_core = CoreCoord{x, y};
                std::vector<uint32_t> res;
                auto sem_base_addr = program.impl().get_sem_base_addr(&unit_mesh, logical_core, CoreType::WORKER);
                slow_dispatch::ReadFromL1(
                    unit_mesh,
                    logical_core,
                    sem_base_addr,
                    program.impl().get_sem_size(&unit_mesh, logical_core, CoreType::WORKER),
                    res);
                std::vector<uint32_t> filtered_res;
                static uint32_t num_u32_to_skip =
                    MetalContext::instance().hal().get_alignment(HalMemType::L1) / sizeof(uint32_t);
                for (size_t i = 0; i < res.size(); i += num_u32_to_skip) {
                    filtered_res.push_back(res.at(i));
                }

                TT_FATAL(filtered_res == golden_sem_values, "Error");
            }
        }
    }
}

// The two disjoint core ranges of the test. On a compute grid of at least 4x4 these are the two 2x2 ranges the test
// has always used. On a smaller grid (e.g. the 2x1 compute grid of the Quasar 2x3_DISPATCH device) each range is a
// single core. Empty if the device has fewer than two compute cores.
std::optional<std::pair<CoreRange, CoreRange>> pick_two_core_ranges(const CoreCoord& grid) {
    if (grid.x >= 4 && grid.y >= 4) {
        return std::make_pair(CoreRange({0, 0}, {1, 1}), CoreRange({2, 2}, {3, 3}));
    }
    if (grid.x >= 2 && grid.y >= 1) {
        return std::make_pair(CoreRange(CoreCoord(0, 0)), CoreRange(CoreCoord(1, 0)));
    }
    if (grid.x >= 1 && grid.y >= 2) {
        return std::make_pair(CoreRange(CoreCoord(0, 0)), CoreRange(CoreCoord(0, 1)));
    }
    return std::nullopt;
}

// A Metal 2.0 program (reader -> compute -> writer, plus NUM_SEMAPHORES semaphores) on a CoreRangeSet of two disjoint
// core ranges: checks that the kernels, dataflow buffers and semaphores are on every core of the set, that the
// semaphores are initialized on every core, and that every core copies the DRAM input to its own L1 buffer.
TEST_F(UnitMeshFixture, CoreRangeSet) {
    const CoreCoord grid = this->device().compute_with_storage_grid_size();
    const auto picked_core_ranges = pick_two_core_ranges(grid);
    if (!picked_core_ranges) {
        GTEST_SKIP() << "Needs at least 2 compute cores (two disjoint core ranges); this device has a " << grid.x << "x"
                     << grid.y << " compute grid.";
    }
    const bool is_quasar = this->device().arch() == tt::ARCH::QUASAR;

    const auto& [core_range_one, core_range_two] = *picked_core_ranges;
    CoreRangeSet core_ranges = CoreRangeSet(std::vector{core_range_one, core_range_two});

    uint32_t single_tile_size = 2 * 1024;
    uint32_t num_tiles = 4;
    uint32_t buffer_size = single_tile_size * num_tiles;

    distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
    auto src_dram_buffer = distributed::MeshBuffer::create(
        buffer_config, {.page_size = buffer_size, .buffer_type = BufferType::DRAM}, &this->device());

    std::map<CoreCoord, std::shared_ptr<distributed::MeshBuffer>> core_to_l1_buffer;
    for (auto core_range : core_ranges.ranges()) {
        auto start = core_range.start_coord;
        auto end = core_range.end_coord;
        for (auto x = start.x; x <= end.x; x++) {
            for (auto y = start.y; y <= end.y; y++) {
                CoreCoord logical_core(x, y);
                auto dst_l1_buffer = distributed::MeshBuffer::create(
                    buffer_config, {.page_size = buffer_size, .buffer_type = BufferType::L1}, &this->device());
                core_to_l1_buffer.emplace(logical_core, dst_l1_buffer);
            }
        }
    }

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

    // The reader reserves and pushes ublocks of 4 tiles (as the Gen 1 reader_unary_push_4.cpp did). It uses the
    // explicit reserve_back/push_back API, so on Quasar it opts out of DFB implicit sync; Wormhole/Blackhole pick
    // the processor/noc through config_1xx.
    constexpr uint32_t reader_ublock_size_tiles = 4;
    DataMovementHardwareConfig reader_hw_config;
    if (is_quasar) {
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
        .compile_time_args = {{kComputeTileCountArg, num_tiles}},
        .hw_config = ComputeHardwareConfig{},
    };

    // Semaphore i starts at value i, except on Quasar, where a SemaphoreSpec only supports an initial value of zero.
    // Limitation on Quasar: with every initial value zero, check_semaphores_are_initialized cannot tell an
    // initialized semaphore from L1 that happened to be zero; Wormhole and Blackhole check the distinct values.
    // (api/test_semaphores.cpp TensixInitializeLegalSemaphores makes the Quasar initialization observable by
    // overwriting the semaphores and running its program a second time.)
    std::vector<SemaphoreSpec> semaphore_specs;
    std::vector<uint32_t> golden_sem_values;
    for (uint32_t i = 0; i < NUM_SEMAPHORES; i++) {
        uint32_t initial_value = is_quasar ? 0 : i;
        SemaphoreSpec semaphore_spec{
            .unique_id = SemaphoreSpecName{"sem_" + std::to_string(i)},
            .target_nodes = core_ranges,
        };
// A non-zero initial value is a deprecated SemaphoreSpec option; it is what this test has always checked on
// Wormhole and Blackhole.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        semaphore_spec.advanced_options.initial_value = initial_value;
#pragma GCC diagnostic pop
        semaphore_specs.push_back(std::move(semaphore_spec));
        golden_sem_values.push_back(initial_value);
    }

    ProgramSpec spec{
        .name = "core_range_set",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {input_dfb_spec, output_dfb_spec},
        .semaphores = semaphore_specs,
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {READER, WRITER, COMPUTE},
            .target_nodes = core_ranges,
        }},
    };

    auto device_range = distributed::MeshCoordinateRange(this->device().shape());
    distributed::MeshWorkload workload;
    workload.add_program(device_range, Program(this->device(), spec));
    Program& program = workload.get_programs().at(device_range);

    check_program_is_mapped_to_correct_cores(program, core_ranges, num_tiles, spec.dataflow_buffers.size());

    program.impl().compile(&this->device());

    std::vector<uint32_t> src_vec =
        create_random_vector_of_bfloat16(buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());
    slow_dispatch::WriteToBuffer(*src_dram_buffer, src_vec);

    ProgramRunArgs::KernelRunArgs reader_run_args{.kernel = READER};
    ProgramRunArgs::KernelRunArgs writer_run_args{.kernel = WRITER};
    for (const auto& [core, dst_l1_buffer] : core_to_l1_buffer) {
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"src_addr", static_cast<uint32_t>(src_dram_buffer->address())},
             {"src_dram_bank_id", 0u},
             {"num_tiles", num_tiles},
             {"ublock_size_tiles", reader_ublock_size_tiles},
             {"reader_only", 0u}});

        auto l1_dst_noc_xy = this->device().virtual_core_from_logical_core(
            dst_l1_buffer->get_reference_buffer()->allocator()->get_logical_core_from_bank_id(0), CoreType::WORKER);

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"dst_addr", static_cast<uint32_t>(dst_l1_buffer->address())},
             {"dst_x", static_cast<uint32_t>(l1_dst_noc_xy.x)},
             {"dst_y", static_cast<uint32_t>(l1_dst_noc_xy.y)},
             {"num_tiles", num_tiles}});
    }
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {reader_run_args, writer_run_args, ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE}};
    program.set_program_run_args(run_args);

    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), workload, /*blocking=*/true);

    check_semaphores_are_initialized(this->device(), program, core_ranges, golden_sem_values);

    for (const auto& [core, dst_l1_buffer] : core_to_l1_buffer) {
        std::vector<uint32_t> result_vec;
        slow_dispatch::ReadFromBuffer(*dst_l1_buffer, result_vec);
        EXPECT_EQ(src_vec, result_vec) << "Mismatch on core " << core.x << "," << core.y;
    }
}

}  // namespace test_core_range_set_ns
