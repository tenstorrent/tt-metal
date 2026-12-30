// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/experimental/trace_allocation_tracker.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt_stl/indestructible.hpp>
#include <array>
#include <cstdlib>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "common/env_lib.hpp"
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "hostdevcommon/kernel_structs.h"
#include "llrt.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt_stl/strong_type.hpp>
#include <tt_stl/cleanup.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <internal/service/service_core_manager.hpp>
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/distributed/mesh_trace.hpp"
#include "tt_metal/impl/allocator/allocator.hpp"
#include "tt_metal/impl/context/metal_context.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"
#include "tests/tt_metal/distributed/utils.hpp"
#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include "tests/tt_metal/tt_metal/dispatch/sub_device_test_utils.hpp"
#include "impl/sub_device/sub_device_impl.hpp"
#include <tt-metalium/data_formats/data_format.hpp>

namespace tt::tt_metal::distributed::test {
namespace {

// Helper functions that return MeshCoordinateRange spanning various parts of the T3000 device.
const MeshCoordinateRange& t3k_bottom_row() {
    static ttsl::Indestructible<MeshCoordinateRange> bottom_row(MeshCoordinate{1, 0}, MeshCoordinate{1, 3});
    return bottom_row.get();
}

const MeshCoordinateRange& t3k_top_row() {
    static ttsl::Indestructible<MeshCoordinateRange> top_row(MeshCoordinate{0, 0}, MeshCoordinate{0, 3});
    return top_row.get();
}

const MeshCoordinateRange& t3k_full_grid() {
    static ttsl::Indestructible<MeshCoordinateRange> full_grid(MeshCoordinate{0, 0}, MeshCoordinate{1, 3});
    return full_grid.get();
}

const MeshCoordinateRange& tg_full_grid() {
    static ttsl::Indestructible<MeshCoordinateRange> full_grid(MeshCoordinate{0, 0}, MeshCoordinate{3, 7});
    return full_grid.get();
}

std::vector<MeshCoordinateRange> tg_all_devices() {
    std::vector<MeshCoordinateRange> devices = {};
    for (const auto& coord : tg_full_grid()) {
        devices.push_back(MeshCoordinateRange(coord, coord));
    }
    return devices;
}

// Define custom fixtures initializing a trace region on the MeshDevice
class MeshTraceTestSuite : public MeshDeviceFixtureBase {
protected:
    MeshTraceTestSuite() : MeshDeviceFixtureBase(Config{.num_cqs = 1, .trace_region_size = (64 << 20)}) {}
};

// Two hardware CQs plus a trace region, so one CQ can capture while the other keeps dispatching.
class MeshTraceMultiCQTestSuite : public MeshDeviceFixtureBase {
protected:
    MeshTraceMultiCQTestSuite() : MeshDeviceFixtureBase(Config{.num_cqs = 2, .trace_region_size = (16 << 20)}) {}
};

class MeshTraceTest2x4 : public MeshDeviceFixtureBase {
protected:
    MeshTraceTest2x4() :
        MeshDeviceFixtureBase(Config{.mesh_shape = MeshShape{2, 4}, .trace_region_size = (64 << 20)}) {}
};

class MeshTraceTest4x8 : public MeshDeviceFixtureBase {
protected:
    MeshTraceTest4x8() :
        MeshDeviceFixtureBase(Config{.mesh_shape = MeshShape{4, 8}, .trace_region_size = (64 << 20)}) {}
};

TEST_F(MeshTraceTestSuite, Sanity) {
    auto random_seed = 10;
    uint32_t seed = tt::parse_env("TT_METAL_SEED", random_seed);
    log_info(tt::LogTest, "Using Test Seed: {}", seed);
    srand(seed);

    uint32_t num_workloads_per_trace = 5;
    uint32_t num_traces = 4;
    uint32_t num_iters = 10;
    uint32_t num_trace_setup_teardown_loops = 10;

    MeshCoordinateRange all_devices(mesh_device_->shape());
    for (int outer_loop = 0; outer_loop < num_trace_setup_teardown_loops; outer_loop++) {
        std::vector<std::shared_ptr<MeshWorkload>> mesh_workloads = {};
        for (int i = 0; i < num_workloads_per_trace * num_traces; i++) {
            auto workload = std::make_shared<MeshWorkload>();
            auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
                *this->mesh_device_, 1, mesh_device_->compute_with_storage_grid_size(), seed);
            workload->add_program(all_devices, std::move(*programs[0]));
            EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);
            mesh_workloads.push_back(workload);
        }

        std::vector<MeshTraceId> trace_ids = {};
        for (int trace_idx = 0; trace_idx < num_traces; trace_idx++) {
            auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
            for (int workload_idx = 0; workload_idx < num_workloads_per_trace; workload_idx++) {
                EnqueueMeshWorkload(
                    mesh_device_->mesh_command_queue(0),
                    *mesh_workloads[(trace_idx * num_workloads_per_trace) + workload_idx],
                    false);
            }
            mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);
            trace_ids.push_back(trace_id);
        }

        for (int i = 0; i < num_iters; i++) {
            for (auto trace_id : trace_ids) {
                mesh_device_->replay_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id, false);
            }
        }
        Finish(mesh_device_->mesh_command_queue(0));

        for (auto trace_id : trace_ids) {
            mesh_device_->release_mesh_trace(trace_id);
        }
    }
}

TEST_F(MeshTraceTest2x4, EltwiseBinaryMeshTrace) {
    std::vector<std::shared_ptr<MeshBuffer>> src0_bufs = {};
    std::vector<std::shared_ptr<MeshBuffer>> src1_bufs = {};
    std::vector<std::shared_ptr<MeshBuffer>> intermed_bufs_0 = {};
    std::vector<std::shared_ptr<MeshBuffer>> intermed_bufs_1 = {};
    std::vector<std::shared_ptr<MeshBuffer>> output_bufs = {};

    CoreCoord worker_grid_size = mesh_device_->compute_with_storage_grid_size();

    // Separate Mesh into top and bottom rows
    const MeshCoordinateRange& row_0 = t3k_top_row();
    const MeshCoordinateRange& row_1 = t3k_bottom_row();
    // Separate Mesh into 3 columns
    MeshCoordinateRange col_0({0, 0}, {1, 1});
    MeshCoordinateRange col_1({0, 2}, {1, 2});
    MeshCoordinateRange col_2({0, 3}, {1, 3});

    // Create first workload: running addition on top row and multiplication on bottom row
    auto programs = tt::tt_metal::distributed::test::utils::create_eltwise_bin_programs(
        mesh_device_, src0_bufs, src1_bufs, intermed_bufs_0);
    auto mesh_workload = MeshWorkload();
    mesh_workload.add_program(row_0, std::move(*programs[0]));
    mesh_workload.add_program(row_1, std::move(*programs[1]));
    // Create second workload: running addition on top row (src1 + intermed0) and multiplication on
    // bottom row (src1 * intermed0)
    auto programs_1 = tt::tt_metal::distributed::test::utils::create_eltwise_bin_programs(
        mesh_device_, intermed_bufs_0, src1_bufs, intermed_bufs_1);
    auto mesh_workload_1 = MeshWorkload();
    mesh_workload_1.add_program(row_0, std::move(*programs_1[1]));
    mesh_workload_1.add_program(row_1, std::move(*programs_1[0]));
    // Create third workload: running addition on 1st col (src1 + intermed1), multiplication on
    // second col (src1 * intermed1) and subtraction on the third col( src1 - intermed1)
    auto programs_2 = tt::tt_metal::distributed::test::utils::create_eltwise_bin_programs(
        mesh_device_, intermed_bufs_1, src1_bufs, output_bufs);
    auto mesh_workload_2 = MeshWorkload();
    mesh_workload_2.add_program(col_0, std::move(*programs_2[0]));
    mesh_workload_2.add_program(col_1, std::move(*programs_2[1]));
    mesh_workload_2.add_program(col_2, std::move(*programs_2[2]));

    // Initialize inputs
    std::vector<uint32_t> src0_vec = create_constant_vector_of_bfloat16(src0_bufs[0]->size(), 2);
    std::vector<uint32_t> src1_vec = create_constant_vector_of_bfloat16(src1_bufs[0]->size(), 3);
    // Write inputs for all cores across the Mesh
    for (std::size_t col_idx = 0; col_idx < worker_grid_size.x; col_idx++) {
        for (std::size_t row_idx = 0; row_idx < worker_grid_size.y; row_idx++) {
            EnqueueWriteMeshBuffer(
                mesh_device_->mesh_command_queue(0), src0_bufs[(col_idx * worker_grid_size.y) + row_idx], src0_vec);
            EnqueueWriteMeshBuffer(
                mesh_device_->mesh_command_queue(0), src1_bufs[(col_idx * worker_grid_size.y) + row_idx], src1_vec);
        }
    }
    // Compile workloads
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), mesh_workload, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), mesh_workload_1, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), mesh_workload_2, false);
    // Capture trace
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), mesh_workload, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), mesh_workload_1, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), mesh_workload_2, false);
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);

    // Run workload multiple times
    for (int i = 0; i < 1000; i++) {
        mesh_device_->replay_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id, false);
    }
    // Verify outputs
    std::vector<uint32_t> expected_values = {18, 18, 45, 12, 12, 12, 27, 6};
    for (std::size_t logical_y = 0; logical_y < mesh_device_->num_rows(); logical_y++) {
        for (std::size_t logical_x = 0; logical_x < mesh_device_->num_cols(); logical_x++) {
            for (std::size_t col_idx = 0; col_idx < worker_grid_size.x; col_idx++) {
                for (std::size_t row_idx = 0; row_idx < worker_grid_size.y; row_idx++) {
                    std::vector<bfloat16> dst_vec = {};
                    ReadShard(
                        mesh_device_->mesh_command_queue(0),
                        dst_vec,
                        output_bufs[(col_idx * worker_grid_size.y) + row_idx],
                        MeshCoordinate(logical_y, logical_x));
                    auto expected_value = expected_values[logical_x + (logical_y * mesh_device_->num_cols())];
                    for (auto val : dst_vec) {
                        EXPECT_EQ(static_cast<float>(val), expected_value);
                    }
                }
            }
        }
    }
    mesh_device_->release_mesh_trace(trace_id);
}

TEST_F(MeshTraceTestSuite, SyncWorkloadsOnSubDeviceTrace) {
    if (mesh_device_->num_devices() == 1) {
        GTEST_SKIP() << "Skipping test for a unit-size mesh device";
    }
    SubDevice sub_device_1(std::array{CoreRangeSet(CoreRange({0, 0}, {2, 2}))});
    SubDevice sub_device_2(std::array{CoreRangeSet(std::vector{CoreRange({3, 3}, {3, 3}), CoreRange({4, 4}, {4, 4})})});

    uint32_t num_iters = 5;
    auto sub_device_manager = mesh_device_->create_sub_device_manager({sub_device_1, sub_device_2}, 3200);
    mesh_device_->load_sub_device_manager(sub_device_manager);

    // Create three variants of the same program set - will be traced on the Mesh differently
    auto [waiter_program_0, syncer_program_0, incrementer_program_0, global_sem_0] =
        create_basic_sync_program(mesh_device_.get(), sub_device_1, sub_device_2);

    auto [waiter_program_1, syncer_program_1, incrementer_program_1, global_sem_1] =
        create_basic_sync_program(mesh_device_.get(), sub_device_1, sub_device_2);

    auto [waiter_program_2, syncer_program_2, incrementer_program_2, global_sem_2] =
        create_basic_sync_program(mesh_device_.get(), sub_device_1, sub_device_2);

    uint32_t num_cols_in_workload = mesh_device_->num_cols() / 2;
    // Left column - first MeshWorkload set
    MeshCoordinateRange left_col({0, 0}, {mesh_device_->num_rows() - 1, num_cols_in_workload - 1});
    // Right column - second MeshWorkload set
    MeshCoordinateRange right_col(
        {0, num_cols_in_workload}, {mesh_device_->num_rows() - 1, mesh_device_->num_cols() - 1});
    // All devices: third MeshWorkload set
    MeshCoordinateRange all_devices(mesh_device_->shape());

    // Initialize and construct all MeshWorkloads running on different SubDevices
    auto waiter_0 = MeshWorkload();
    auto syncer_0 = MeshWorkload();
    auto incrementer_0 = MeshWorkload();

    auto waiter_1 = MeshWorkload();
    auto syncer_1 = MeshWorkload();
    auto incrementer_1 = MeshWorkload();

    auto waiter_2 = MeshWorkload();
    auto syncer_2 = MeshWorkload();
    auto incrementer_2 = MeshWorkload();

    waiter_0.add_program(left_col, std::move(waiter_program_0));
    syncer_0.add_program(left_col, std::move(syncer_program_0));
    incrementer_0.add_program(left_col, std::move(incrementer_program_0));

    waiter_1.add_program(right_col, std::move(waiter_program_1));
    syncer_1.add_program(right_col, std::move(syncer_program_1));
    incrementer_1.add_program(right_col, std::move(incrementer_program_1));

    waiter_2.add_program(all_devices, std::move(waiter_program_2));
    syncer_2.add_program(all_devices, std::move(syncer_program_2));
    incrementer_2.add_program(all_devices, std::move(incrementer_program_2));

    // Compile all MeshWorkloads
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), waiter_0, false);
    mesh_device_->set_sub_device_stall_group({{SubDeviceId{0}}});
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), syncer_0, true);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), incrementer_0, false);
    mesh_device_->reset_sub_device_stall_group();
    Finish(mesh_device_->mesh_command_queue(0));

    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), waiter_1, false);
    mesh_device_->set_sub_device_stall_group({{SubDeviceId{0}}});
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), syncer_1, true);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), incrementer_1, false);
    mesh_device_->reset_sub_device_stall_group();
    Finish(mesh_device_->mesh_command_queue(0));

    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), waiter_2, false);
    mesh_device_->set_sub_device_stall_group({{SubDeviceId{0}}});
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), syncer_2, true);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), incrementer_2, false);
    mesh_device_->reset_sub_device_stall_group();
    Finish(mesh_device_->mesh_command_queue(0));

    // Capture trace
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), waiter_0, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), syncer_0, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), incrementer_0, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), waiter_1, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), syncer_1, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), incrementer_1, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), waiter_2, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), syncer_2, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), incrementer_2, false);
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);

    // Run trace on all SubDevices in the Mesh
    for (uint32_t i = 0; i < num_iters; i++) {
        mesh_device_->replay_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id, false);
    }
    Finish(mesh_device_->mesh_command_queue(0));
    mesh_device_->release_mesh_trace(trace_id);
}

TEST_F(MeshTraceTestSuite, DataCopyOnSubDevicesTrace) {
    if (mesh_device_->num_devices() == 1) {
        GTEST_SKIP() << "Skipping test for a unit-size mesh device";
    }
    // Create 4 SubDevices
    SubDevice sub_device_1(std::array{CoreRangeSet(CoreRange({0, 0}, {0, 0}))});  // Sync with host
    SubDevice sub_device_2(std::array{CoreRangeSet(CoreRange({1, 1}, {1, 1}))});  // Run datacopy
    SubDevice sub_device_3(std::array{CoreRangeSet(
        CoreRange({2, 2}, {2, 2}))});  // Dummy - use this for blocking operations when using persistent kernels
    SubDevice sub_device_4(std::array{CoreRangeSet(CoreRange({3, 3}, {3, 3}))});  // Run addition

    // Create and Load SubDeviceConfig on the mesh
    auto sub_device_manager =
        mesh_device_->create_sub_device_manager({sub_device_1, sub_device_2, sub_device_3, sub_device_4}, 3200);
    mesh_device_->load_sub_device_manager(sub_device_manager);

    // Create IO Buffers
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);
    uint32_t num_tiles = 32;
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size * num_tiles, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = true};

    ReplicatedBufferConfig global_buffer_config{
        .size = single_tile_size * num_tiles,
    };
    auto input_buf = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());
    auto output_buf = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    // Query coords for syncer, datacopy and addition workloads
    auto syncer_coord = sub_device_1.impl()->cores(HalProgrammableCoreType::TENSIX).ranges().at(0).start_coord;
    auto syncer_core = CoreRangeSet(CoreRange(syncer_coord, syncer_coord));
    auto syncer_core_phys = mesh_device_->worker_core_from_logical_core(syncer_coord);
    auto datacopy_coord = sub_device_2.impl()->cores(HalProgrammableCoreType::TENSIX).ranges().at(0).start_coord;
    auto datacopy_core = CoreRangeSet(CoreRange(datacopy_coord, datacopy_coord));
    auto datacopy_core_phys = mesh_device_->worker_core_from_logical_core(datacopy_coord);
    auto add_coord = sub_device_4.impl()->cores(HalProgrammableCoreType::TENSIX).ranges().at(0).start_coord;
    auto add_core = CoreRangeSet(CoreRange(add_coord, add_coord));
    auto add_core_phys = mesh_device_->worker_core_from_logical_core(add_coord);

    // Create global semaphore for syncing between programs
    auto all_cores = syncer_core.merge(datacopy_core).merge(add_core);
    auto global_sem = GlobalSemaphore(*mesh_device_, all_cores, 0);

    // Program syncs with host and notifies downstream datacopy or addition program
    Program sync_and_incr_program = CreateProgram(*this->mesh_device_);
    auto sync_kernel = CreateKernel(
        sync_and_incr_program,
        "tests/tt_metal/tt_metal/test_kernels/misc/sub_device/sync_and_increment.cpp",
        syncer_core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    std::array<uint32_t, 3> sync_rt_args = {global_sem.address(), datacopy_core_phys.x, datacopy_core_phys.y};
    SetRuntimeArgs(sync_and_incr_program, sync_kernel, syncer_core, sync_rt_args);
    // Program copies data from dram once notified
    Program datacopy_program = CreateProgram(*this->mesh_device_);
    auto datacopy_kernel = CreateKernel(
        datacopy_program,
        "tests/tt_metal/tt_metal/test_kernels/misc/sub_device/sync_and_datacopy.cpp",
        datacopy_core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    std::array<uint32_t, 6> datacopy_rt_args = {
        global_sem.address(), 0, 0, input_buf->address(), output_buf->address(), num_tiles};
    SetRuntimeArgs(datacopy_program, datacopy_kernel, datacopy_core, datacopy_rt_args);
    constexpr uint32_t src0_cb_index = CBIndex::c_0;
    CircularBufferConfig cb_src0_config =
        CircularBufferConfig(single_tile_size * num_tiles, {{src0_cb_index, DataFormat::UInt32}})
            .set_page_size(src0_cb_index, single_tile_size);
    CreateCircularBuffer(datacopy_program, datacopy_core, cb_src0_config);
    // Program copies data from DRAM, does addition in RISC once notified
    Program add_program = CreateProgram(*this->mesh_device_);
    auto add_kernel = CreateKernel(
        add_program,
        "tests/tt_metal/tt_metal/test_kernels/misc/sub_device/sync_and_add.cpp",
        datacopy_core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    std::array<uint32_t, 9> add_rt_args = {
        global_sem.address(),
        0,
        0,
        input_buf->address(),
        output_buf->address(),
        num_tiles,
        add_core_phys.x,
        add_core_phys.y,
        1};
    SetRuntimeArgs(add_program, add_kernel, datacopy_core, add_rt_args);
    CreateCircularBuffer(add_program, datacopy_core, cb_src0_config);
    // Same program as above, but runs on different SubDevice. Reads from DRAM, once
    // notified by previous program
    Program add_program_2 = CreateProgram(*this->mesh_device_);
    auto add_kernel_2 = CreateKernel(
        add_program_2,
        "tests/tt_metal/tt_metal/test_kernels/misc/sub_device/sync_and_add.cpp",
        add_core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    std::array<uint32_t, 9> add_rt_args_2 = {
        global_sem.address(), 0, 0, output_buf->address(), output_buf->address(), num_tiles, 0, 0, 2};
    SetRuntimeArgs(add_program_2, add_kernel_2, add_core, add_rt_args_2);
    CreateCircularBuffer(add_program_2, add_core, cb_src0_config);

    uint32_t num_cols_in_workload = mesh_device_->num_cols() / 2;
    MeshCoordinateRange devices(mesh_device_->shape());
    MeshCoordinateRange left_col({0, 0}, {mesh_device_->num_rows() - 1, num_cols_in_workload - 1});
    MeshCoordinateRange right_col(
        {0, num_cols_in_workload}, {mesh_device_->num_rows() - 1, mesh_device_->num_cols() - 1});

    // Create and initialize MeshWorkloads
    auto syncer_mesh_workload = MeshWorkload();
    auto datacopy_mesh_workload = MeshWorkload();
    auto add_mesh_workload = MeshWorkload();
    // Sync program goes to entire Mesh
    syncer_mesh_workload.add_program(devices, std::move(sync_and_incr_program));
    // Datacopy goes to top row
    datacopy_mesh_workload.add_program(left_col, std::move(datacopy_program));
    // First addition goes to bottom row
    datacopy_mesh_workload.add_program(right_col, std::move(add_program));
    // Second addition goes to bottom row
    add_mesh_workload.add_program(right_col, std::move(add_program_2));

    // Compile and load workloads
    mesh_device_->set_sub_device_stall_group({{SubDeviceId{2}}});
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), syncer_mesh_workload, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), datacopy_mesh_workload, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), add_mesh_workload, false);

    for (auto device_id : mesh_device_->get_device_ids()) {
        tt::tt_metal::MetalContext::instance().get_cluster().write_core(
            device_id, syncer_core_phys, std::vector<uint32_t>{1}, global_sem.address());
    }

    // Capture Trace
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), syncer_mesh_workload, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), datacopy_mesh_workload, false);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), add_mesh_workload, false);
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);
    // Run trace and verify outputs
    for (int i = 0; i < 50; i++) {
        mesh_device_->replay_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id, false);

        std::vector<uint32_t> src_vec(input_buf->size() / sizeof(uint32_t));
        std::iota(src_vec.begin(), src_vec.end(), i);
        // Block after this write on host, since the global semaphore update starting the
        // program goes through an independent path (UMD) and can go out of order wrt the
        // buffer data
        mesh_device_->set_sub_device_stall_group({{SubDeviceId{2}}});
        EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), input_buf, src_vec, true);

        for (auto device_id : mesh_device_->get_device_ids()) {
            tt::tt_metal::MetalContext::instance().get_cluster().write_core(
                device_id, syncer_core_phys, std::vector<uint32_t>{1}, global_sem.address());
        }
        mesh_device_->reset_sub_device_stall_group();
        for (const auto& device_coord : left_col) {
            std::vector<uint32_t> dst_vec;
            ReadShard(mesh_device_->mesh_command_queue(0), dst_vec, output_buf, device_coord);
            EXPECT_EQ(dst_vec, src_vec);
        }

        for (const auto& device_coord : right_col) {
            std::vector<uint32_t> dst_vec;
            ReadShard(mesh_device_->mesh_command_queue(0), dst_vec, output_buf, device_coord);
            for (int j = 0; j < dst_vec.size(); j++) {
                EXPECT_EQ(dst_vec[j], src_vec[j] + 3);
            }
        }
    }
    mesh_device_->release_mesh_trace(trace_id);
}

TEST_F(MeshTraceTestSuite, MeshTraceAsserts) {
    auto random_seed = 10;
    uint32_t seed = tt::parse_env("TT_METAL_SEED", random_seed);
    log_info(tt::LogTest, "Using Test Seed: {}", seed);
    srand(seed);
    MeshCoordinateRange all_devices(mesh_device_->shape());
    auto workload = std::make_shared<MeshWorkload>();
    auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
        *this->mesh_device_, 1, mesh_device_->compute_with_storage_grid_size(), seed);
    workload->add_program(all_devices, std::move(*programs[0]));
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    try {
        EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, true);
        FAIL() << "Expected EnqueueMeshWorkload to fail while tracing uncached program binaries";
    } catch (const std::runtime_error& e) {
        const std::string error_message = e.what();
        EXPECT_NE(error_message.find("Cannot load new binaries during trace capture."), std::string::npos);
        EXPECT_NE(error_message.find("Warm up before capturing a trace."), std::string::npos);
    }
    EXPECT_THROW(Finish(mesh_device_->mesh_command_queue(0)), std::runtime_error);
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);
}

TEST_F(MeshTraceTest2x4, NonConvexGridTrace) {
    // Create a non-convex grid pattern by using non-contiguous device ranges
    MeshCoordinateRange top_left_corner({0, 0}, {0, 1});      // Devices (0,0) to (0,1)
    MeshCoordinateRange bottom_right_corner({1, 2}, {1, 3});  // Devices (1,2) to (1,3)

    auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
        *this->mesh_device_, 2, mesh_device_->compute_with_storage_grid_size(), 0);

    auto mesh_workload = std::make_shared<MeshWorkload>();
    mesh_workload->add_program(top_left_corner, std::move(*programs[0]));
    mesh_workload->add_program(bottom_right_corner, std::move(*programs[1]));

    // Compile workload first
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *mesh_workload, false);
    Finish(mesh_device_->mesh_command_queue(0));

    // Capture trace with non-convex grid
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *mesh_workload, false);
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);

    // Replay trace multiple times to ensure it works correctly
    for (int i = 0; i < 100; i++) {
        mesh_device_->replay_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id, false);
    }
    Finish(mesh_device_->mesh_command_queue(0));

    // Cleanup
    mesh_device_->release_mesh_trace(trace_id);
}

TEST_F(MeshTraceTest2x4, SingleDeviceTraceReplay) {
    // Leaves out all other devices, including remote chips (#60338)
    auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
        *this->mesh_device_, 1, mesh_device_->compute_with_storage_grid_size(), 0);

    auto mesh_workload = std::make_shared<MeshWorkload>();
    mesh_workload->add_program(MeshCoordinateRange({0, 0}, {0, 0}), std::move(*programs[0]));

    // Compile workload first
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *mesh_workload, false);
    Finish(mesh_device_->mesh_command_queue(0));

    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *mesh_workload, false);
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);

    for (int i = 0; i < 100; i++) {
        mesh_device_->replay_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id, false);
    }
    Finish(mesh_device_->mesh_command_queue(0));

    mesh_device_->release_mesh_trace(trace_id);
}

// Sweep Tests on T3K and TG
void run_heterogenous_trace_sweep(
    const std::shared_ptr<MeshDevice>& mesh_device,
    const std::vector<std::vector<MeshCoordinateRange>>& workload_grids) {
    auto random_seed = 10;
    uint32_t seed = tt::parse_env("TT_METAL_SEED", random_seed);
    log_info(tt::LogTest, "Using Test Seed: {}", seed);
    srand(seed);

    uint32_t num_workloads = 10;

    std::vector<std::shared_ptr<MeshWorkload>> mesh_workloads = {};

    for (const auto& workload_grid : workload_grids) {
        for (int i = 0; i < num_workloads; i++) {
            auto workload = std::make_shared<MeshWorkload>();
            for (const auto& program_grid : workload_grid) {
                auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
                    *mesh_device, 1, mesh_device->compute_with_storage_grid_size(), seed);
                workload->add_program(program_grid, std::move(*programs[0]));
            }
            EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), *workload, false);
            mesh_workloads.push_back(workload);
        }
    }
    auto trace_id = mesh_device->begin_mesh_trace(mesh_device->mesh_command_queue(0));
    for (auto& workload : mesh_workloads) {
        EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), *workload, false);
    }
    mesh_device->end_mesh_trace(mesh_device->mesh_command_queue(0), trace_id);
    for (int i = 0; i < 50; i++) {
        mesh_device->replay_mesh_trace(mesh_device->mesh_command_queue(0), trace_id, false);
    }
    Finish(mesh_device->mesh_command_queue(0));
    mesh_device->release_mesh_trace(trace_id);
}

class MeshTraceSweepTest2x4 : public MeshTraceTest2x4,
                              public testing::WithParamInterface<std::vector<std::vector<MeshCoordinateRange>>> {};

class MeshTraceSweepTest4x8 : public MeshTraceTest4x8,
                              public testing::WithParamInterface<std::vector<std::vector<MeshCoordinateRange>>> {};

TEST_P(MeshTraceSweepTest2x4, Sweep) { run_heterogenous_trace_sweep(mesh_device_, GetParam()); }

TEST_P(MeshTraceSweepTest4x8, Sweep) { run_heterogenous_trace_sweep(mesh_device_, GetParam()); }

INSTANTIATE_TEST_SUITE_P(
    MeshTraceSweepTest2x4Tests,
    MeshTraceSweepTest2x4,
    ::testing::Values(
        std::vector<std::vector<MeshCoordinateRange>>({
            {t3k_full_grid()},
            // Run on single center column:
            {MeshCoordinateRange({0, 1}, {1, 1})},
            // Run on single device - top row, center:
            {MeshCoordinateRange({0, 2}, {0, 2})},
            // Run on bottom right device:
            {MeshCoordinateRange({1, 3}, {1, 3})},
            // Run on top left device:
            {MeshCoordinateRange({0, 0}, {0, 0})},
            {t3k_full_grid()},
        }),
        std::vector<std::vector<MeshCoordinateRange>>({
            {t3k_full_grid()},
            // Split grid into 4 columns:
            {MeshCoordinateRange({0, 1}, {1, 1}),
             MeshCoordinateRange({0, 2}, {1, 2}),
             MeshCoordinateRange({0, 3}, {1, 3}),
             MeshCoordinateRange({0, 0}, {1, 0})},
            // Split grid into 2 rows:
            {t3k_top_row(), t3k_bottom_row()},
        }),
        std::vector<std::vector<MeshCoordinateRange>>({
            {t3k_full_grid()},
            // Split grid into 2 rows:
            {t3k_top_row(), t3k_bottom_row()},
            // Split grid into 2 columns:
            {MeshCoordinateRange({0, 0}, {1, 1}),  //
             MeshCoordinateRange({0, 2}, {1, 3})},
            // Split grid into 3 columns:
            {MeshCoordinateRange({0, 0}, {1, 1}),  //
             MeshCoordinateRange({0, 2}, {1, 2}),  //
             MeshCoordinateRange({0, 3}, {1, 3})},
            // Split grid into 4 columns:
            {MeshCoordinateRange({0, 0}, {1, 0}),  //
             MeshCoordinateRange({0, 1}, {1, 1}),  //
             MeshCoordinateRange({0, 2}, {1, 2}),  //
             MeshCoordinateRange({0, 3}, {1, 3})},
        }),
        std::vector<std::vector<MeshCoordinateRange>>({
            {t3k_full_grid()},
            // Run on individual devices:
            {MeshCoordinateRange({0, 0}, {0, 0}),
             MeshCoordinateRange({0, 1}, {0, 1}),
             MeshCoordinateRange({0, 2}, {0, 2}),
             MeshCoordinateRange({0, 3}, {0, 3}),
             MeshCoordinateRange({1, 0}, {1, 0}),
             MeshCoordinateRange({1, 1}, {1, 1}),
             MeshCoordinateRange({1, 2}, {1, 2}),
             MeshCoordinateRange({1, 3}, {1, 3})},
            // Run on 2 center columns:
            {MeshCoordinateRange({0, 1}, {1, 2})},
            // Run on single center column:
            {MeshCoordinateRange({0, 2}, {1, 2})},
            // Run on 2 devices on the bottom row:
            {MeshCoordinateRange({1, 1}, {1, 2})},
        }),
        std::vector<std::vector<MeshCoordinateRange>>({
            // Split grid into 4 columns:
            {MeshCoordinateRange({0, 0}, {1, 0}),
             MeshCoordinateRange({0, 1}, {1, 1}),
             MeshCoordinateRange({0, 2}, {1, 2}),
             MeshCoordinateRange({0, 3}, {1, 3})},
            // Split grid into 2 rows:
            {t3k_top_row(), t3k_bottom_row()},
            {t3k_full_grid()},
            {t3k_top_row()},
            {t3k_bottom_row()},
        }),
        std::vector<std::vector<MeshCoordinateRange>>({
            {t3k_top_row()},
            {t3k_bottom_row()},
            // Run on left most column only:
            {MeshCoordinateRange({0, 0}, {1, 0})},
            // Run on right most 3-columns only:
            {MeshCoordinateRange({0, 1}, {1, 3})},
            // Run on left most 2-columns only:
            {MeshCoordinateRange({0, 0}, {1, 1})},
            // Full grid:
            {MeshCoordinateRange({0, 0}, {1, 3})},
        }),
        std::vector<std::vector<MeshCoordinateRange>>({
            // Run on individual devices:
            {MeshCoordinateRange({0, 0}, {0, 0}),
             MeshCoordinateRange({0, 1}, {0, 1}),
             MeshCoordinateRange({0, 2}, {0, 2}),
             MeshCoordinateRange({0, 3}, {0, 3}),
             MeshCoordinateRange({1, 0}, {1, 0}),
             MeshCoordinateRange({1, 1}, {1, 1}),
             MeshCoordinateRange({1, 2}, {1, 2}),
             MeshCoordinateRange({1, 3}, {1, 3})},
            {t3k_top_row()},
            {t3k_bottom_row()},
            {t3k_full_grid()},
        })));

INSTANTIATE_TEST_SUITE_P(
    MeshTraceSweepTest4x8Tests,
    MeshTraceSweepTest4x8,
    ::testing::Values(
        std::vector<std::vector<MeshCoordinateRange>>({
            // Run on full grid
            {tg_full_grid()},
            // Run on top two rows
            {MeshCoordinateRange({0, 0}, {1, 7})},
            // Run on bottom two rows:
            {MeshCoordinateRange({2, 0}, {3, 7})},
            // Run on middle column
            {MeshCoordinateRange({0, 1}, {3, 2})},
            {tg_full_grid()},
        }),
        std::vector<std::vector<MeshCoordinateRange>>({
            // Split into 4 columns
            {MeshCoordinateRange({0, 0}, {3, 1}),
             MeshCoordinateRange({0, 2}, {3, 3}),
             MeshCoordinateRange({0, 4}, {3, 5}),
             MeshCoordinateRange({0, 6}, {3, 7})},
            // Run on full grid
            {tg_full_grid()},
        }),
        std::vector<std::vector<MeshCoordinateRange>>({
            // Run on full grid
            {tg_full_grid()},
            // Run on middle columns
            {MeshCoordinateRange({0, 1}, {3, 2})},
            // Split into 4 rows
            {MeshCoordinateRange({0, 0}, {0, 7}),
             MeshCoordinateRange({1, 0}, {1, 7}),
             MeshCoordinateRange({2, 0}, {2, 7}),
             MeshCoordinateRange({3, 0}, {3, 7})},
            // Split into 8 columns
            {MeshCoordinateRange({0, 0}, {3, 0}),
             MeshCoordinateRange({0, 1}, {3, 1}),
             MeshCoordinateRange({0, 2}, {3, 2}),
             MeshCoordinateRange({0, 3}, {3, 3}),
             MeshCoordinateRange({0, 4}, {3, 4}),
             MeshCoordinateRange({0, 5}, {3, 5}),
             MeshCoordinateRange({0, 6}, {3, 6}),
             MeshCoordinateRange({0, 7}, {3, 7})},
        }),
        std::vector<std::vector<MeshCoordinateRange>>({// Run on full grid
                                                       {tg_full_grid()},
                                                       // Run on top left device
                                                       {MeshCoordinateRange({0, 0}, {0, 0})},
                                                       // Run on individual devices
                                                       tg_all_devices(),
                                                       // Run on top 3 rows (split into 2)
                                                       {MeshCoordinateRange({0, 0}, {0, 7}),
                                                        MeshCoordinateRange({1, 0}, {2, 7})},
                                                       // Run on all columns but the first
                                                       {MeshCoordinateRange({0, 1}, {3, 7})}}),
        std::vector<std::vector<MeshCoordinateRange>>({// Run on individual devices
                                                       tg_all_devices(),
                                                       // Run on full grid
                                                       {tg_full_grid()},
                                                       // Run on middle columns
                                                       {MeshCoordinateRange({0, 1}, {3, 3})}})));

// Tests for dynamic trace buffer allocation (trace_region_size = 0)
class MeshTraceDynamicAllocationTestSuite : public MeshDeviceFixtureBase {
protected:
    MeshTraceDynamicAllocationTestSuite() : MeshDeviceFixtureBase(Config{.num_cqs = 1, .trace_region_size = 0}) {}
};

TEST_F(MeshTraceDynamicAllocationTestSuite, BasicTraceWithZeroTraceRegion) {
    // Verify trace capture and replay works when trace_region_size=0 with no tensor allocations during trace
    uint32_t num_workloads = 3;
    uint32_t num_replays = 5;

    MeshCoordinateRange all_devices(mesh_device_->shape());
    std::vector<std::shared_ptr<MeshWorkload>> mesh_workloads = {};

    // Create workloads before trace capture
    for (uint32_t i = 0; i < num_workloads; i++) {
        auto workload = std::make_shared<MeshWorkload>();
        auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
            *this->mesh_device_, 1, mesh_device_->compute_with_storage_grid_size(), 42);
        workload->add_program(all_devices, std::move(*programs[0]));
        EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);
        mesh_workloads.push_back(workload);
    }

    // Capture trace
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    for (auto& workload : mesh_workloads) {
        EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);
    }
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);

    // Replay trace multiple times
    for (uint32_t i = 0; i < num_replays; i++) {
        mesh_device_->replay_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id, false);
    }
    Finish(mesh_device_->mesh_command_queue(0));

    mesh_device_->release_mesh_trace(trace_id);
}

TEST_F(MeshTraceDynamicAllocationTestSuite, TraceWithSmallAllocationsDuringCapture) {
    // Verify trace works when small allocations during capture don't overlap
    MeshCoordinateRange all_devices(mesh_device_->shape());

    // Create a workload
    auto workload = std::make_shared<MeshWorkload>();
    auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
        *this->mesh_device_, 1, mesh_device_->compute_with_storage_grid_size(), 123);
    workload->add_program(all_devices, std::move(*programs[0]));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);

    // Begin trace capture
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));

    // Allocate a small DRAM buffer during trace (simulating tensor allocation)
    // Use a small size to ensure no overlap
    constexpr size_t small_buffer_size = 1024 * 1024;  // 1MB
    ReplicatedBufferConfig global_buffer_config{.size = small_buffer_size};
    DeviceLocalBufferConfig device_local_config{
        .page_size = small_buffer_size,
        .buffer_type = BufferType::DRAM,
        .bottom_up = true  // bottom_up = true (like tensor allocations)
    };
    auto small_buffer = MeshBuffer::create(global_buffer_config, device_local_config, mesh_device_.get());

    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);

    // End trace capture (should succeed - no overlap)
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);

    // Deallocate buffer and replay trace
    small_buffer.reset();
    mesh_device_->replay_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id, false);
    Finish(mesh_device_->mesh_command_queue(0));

    mesh_device_->release_mesh_trace(trace_id);
}

TEST_F(MeshTraceDynamicAllocationTestSuite, MultipleLiveTracesValidateAgainstMaxHighWaterMark) {
    MeshCoordinateRange all_devices(mesh_device_->shape());

    MeshWorkload workload;
    auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
        *this->mesh_device_, 1, mesh_device_->compute_with_storage_grid_size(), 321);
    workload.add_program(all_devices, std::move(*programs[0]));

    const auto worker_grid_size = mesh_device_->compute_with_storage_grid_size();
    SubDevice sub_device(std::array{CoreRangeSet(CoreRange({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1}))});
    auto sub_device_manager = mesh_device_->create_sub_device_manager({sub_device}, 0);

    // Warm up the workload under both managers before trace capture.
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), workload, false);
    Finish(mesh_device_->mesh_command_queue(0));
    mesh_device_->load_sub_device_manager(sub_device_manager);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), workload, false);
    Finish(mesh_device_->mesh_command_queue(0));
    mesh_device_->clear_loaded_sub_device_manager();

    // First measure where an otherwise identical trace is placed and how much per-bank address space it occupies.
    // Releasing this calibration trace restores the allocator to the state used by the traces under test.
    auto calibration_trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), workload, false);
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), calibration_trace_id);
    auto calibration_trace = mesh_device_->get_mesh_trace(calibration_trace_id);
    const DeviceAddr trace_buffer_address = calibration_trace->mesh_buffer->address();
    const DeviceAddr dram_alignment = calibration_trace->mesh_buffer->alignment();
    mesh_device_->release_mesh_trace(calibration_trace_id);
    calibration_trace.reset();

    // Find the lowest allocatable DRAM address. The HWM buffer is sized to occupy the address range from this
    // address up to, but not including, trace_buffer_address.
    const uint32_t num_dram_banks = mesh_device_->allocator()->get_num_banks(BufferType::DRAM);
    ReplicatedBufferConfig probe_config{.size = dram_alignment * num_dram_banks};
    DeviceLocalBufferConfig lowest_address_config{
        .page_size = dram_alignment, .buffer_type = BufferType::DRAM, .bottom_up = true};
    auto probe = MeshBuffer::create(probe_config, lowest_address_config, mesh_device_.get());
    const DeviceAddr dram_base_address = probe->address();
    probe.reset();

    const DeviceAddr hwm_size_per_bank = trace_buffer_address - dram_base_address;
    ReplicatedBufferConfig hwm_buffer_config{.size = hwm_size_per_bank * num_dram_banks};

    // Trace A records a high water mark at the start of its own top-down trace buffer. This is valid for A.
    auto trace_a_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), workload, false);
    auto hwm_buffer = MeshBuffer::create(hwm_buffer_config, lowest_address_config, mesh_device_.get());
    hwm_buffer.reset();
    mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_a_id);

    // Trace B belongs to another manager and has no DRAM activity of its own. Its address is immediately lower than
    // A's, inside A's replay footprint.
    mesh_device_->load_sub_device_manager(sub_device_manager);
    auto trace_b_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), workload, false);
    EXPECT_THAT(
        [&]() { mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_b_id); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("maximum live trace high water mark")));

    mesh_device_->release_mesh_trace(trace_b_id);
    mesh_device_->clear_loaded_sub_device_manager();
    mesh_device_->release_mesh_trace(trace_a_id);
    mesh_device_->remove_sub_device_manager(sub_device_manager);
}

TEST_F(MeshTraceDynamicAllocationTestSuite, TraceOverlapDetection) {
    // Verify TT_FATAL is raised when trace buffer would overlap with allocations made during trace
    MeshCoordinateRange all_devices(mesh_device_->shape());

    // Create a workload
    auto workload = std::make_shared<MeshWorkload>();
    auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
        *this->mesh_device_, 1, mesh_device_->compute_with_storage_grid_size(), 456);
    workload->add_program(all_devices, std::move(*programs[0]));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);

    // Begin trace capture - this starts high water mark tracking
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));

    // Record many command iterations to make the trace buffer larger
    for (uint32_t i = 0; i < 1000; i++) {
        EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);
    }

    // Allocate as many buffers as possible DURING trace capture (bottom-up, like tensor allocations)
    // This increases the high water mark, which should cause overlap with the trace buffer
    std::vector<std::shared_ptr<MeshBuffer>> blocking_buffers;
    constexpr size_t min_buffer_size = 4 * 1024;            // 4KB minimum
    constexpr size_t max_buffer_size = 1024 * 1024 * 1024;  // 1GB max per buffer
    size_t current_buffer_size = max_buffer_size;
    size_t total_allocated = 0;

    // Keep allocating buffers until we can't allocate even the minimum size
    while (current_buffer_size >= min_buffer_size) {
        try {
            ReplicatedBufferConfig global_buffer_config{.size = current_buffer_size};
            DeviceLocalBufferConfig device_local_config{
                .page_size = current_buffer_size,
                .buffer_type = BufferType::DRAM,
                .bottom_up = true  // bottom_up = true (like tensor allocations)
            };
            auto buffer = MeshBuffer::create(global_buffer_config, device_local_config, mesh_device_.get());
            blocking_buffers.push_back(buffer);
            total_allocated += current_buffer_size;
            // Successfully allocated, try same size again
        } catch (...) {
            // Failed to allocate at this size, try smaller
            current_buffer_size /= 2;
        }
    }

    log_info(
        tt::LogTest,
        "Allocated {} buffers totaling {} bytes during trace capture",
        blocking_buffers.size(),
        total_allocated);

    if (blocking_buffers.empty()) {
        // Could not allocate any buffer - fail test
        mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);
        mesh_device_->release_mesh_trace(trace_id);
        ASSERT_TRUE(false) << "Could not allocate any blocking buffers for overlap test";
    }

    // Delete all buffers before ending trace - high water mark should still reflect peak allocation
    blocking_buffers.clear();

    // Try to end trace - this should detect overlap between trace buffer and high water mark
    bool overlap_detected = false;
    try {
        mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);
        // If we get here, no overlap was detected
    } catch (const std::runtime_error& e) {
        std::string error_msg = e.what();
        if (error_msg.find("overlap") != std::string::npos || error_msg.find("high water mark") != std::string::npos) {
            overlap_detected = true;
        } else {
            // Re-throw unexpected errors
            throw;
        }
    }
    ASSERT_TRUE(overlap_detected) << "Overlap detected - trace buffer conflicted with allocations made during trace";
}

TEST_F(MeshTraceDynamicAllocationTestSuite, TraceWithTopDownAllocationsDetectsOverlap) {
    // Verify that top-down allocations during trace capture cause overlap detection
    // The trace buffer itself is allocated top-down, so it will conflict with top-down allocations made during trace
    MeshCoordinateRange all_devices(mesh_device_->shape());

    // Create a workload
    auto workload = std::make_shared<MeshWorkload>();
    auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
        *this->mesh_device_, 1, mesh_device_->compute_with_storage_grid_size(), 789);
    workload->add_program(all_devices, std::move(*programs[0]));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);

    // Begin trace capture - this starts high water mark tracking
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));

    // Record many command iterations to make the trace buffer large
    for (uint32_t i = 0; i < 1000; i++) {
        EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);
    }

    // Allocate a large top-down DRAM buffer during trace capture
    // This will be tracked in the high water mark
    constexpr size_t buffer_size = 512 * 1024 * 1024;  // 512MB - large enough to likely cause overlap

    ReplicatedBufferConfig global_buffer_config{.size = buffer_size};
    DeviceLocalBufferConfig top_down_config{
        .page_size = buffer_size,
        .buffer_type = BufferType::DRAM,
        .bottom_up = false  // Top-down allocation
    };

    std::shared_ptr<MeshBuffer> top_down_buffer;
    try {
        top_down_buffer = MeshBuffer::create(global_buffer_config, top_down_config, mesh_device_.get());
    } catch (...) {
        // If we can't allocate the buffer, fail the test
        mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);
        mesh_device_->release_mesh_trace(trace_id);
        ASSERT_TRUE(false) << "Could not allocate large top-down buffer for overlap test";
    }

    log_info(tt::LogTest, "Allocated {} MB top-down buffer during trace", buffer_size / (1024 * 1024));

    // Deallocate the buffer before ending trace
    // The high water mark should still remember it was there
    top_down_buffer.reset();

    // Try to end trace - the trace buffer (also top-down) should overlap with where the top-down buffer was
    bool overlap_detected = false;
    try {
        mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);
        // If we get here, no overlap was detected
    } catch (const std::runtime_error& e) {
        std::string error_msg = e.what();
        if (error_msg.find("overlap") != std::string::npos || error_msg.find("high water mark") != std::string::npos) {
            overlap_detected = true;
        } else {
            // Re-throw unexpected errors
            throw;
        }
    }
    ASSERT_TRUE(overlap_detected) << "Overlap detected - trace buffer conflicted with top-down allocation";
}

TEST_F(MeshTraceDynamicAllocationTestSuite, TraceOverlapDetectionWithAllocationsBefore) {
    // Verify that high water mark tracks allocations made before trace capture that are deallocated during trace.
    MeshCoordinateRange all_devices(mesh_device_->shape());

    // Create a workload
    auto workload = std::make_shared<MeshWorkload>();
    auto programs = tt::tt_metal::distributed::test::utils::create_random_programs(
        *this->mesh_device_, 1, mesh_device_->compute_with_storage_grid_size(), 999);
    workload->add_program(all_devices, std::move(*programs[0]));
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);

    // Allocate buffers BEFORE trace capture starts
    // These will NOT be tracked initially since tracking hasn't started yet
    std::vector<std::shared_ptr<MeshBuffer>> pre_existing_buffers;
    constexpr size_t min_buffer_size = 4 * 1024;            // 4KB minimum
    constexpr size_t max_buffer_size = 1024 * 1024 * 1024;  // 1GB max per buffer
    size_t current_buffer_size = max_buffer_size;
    size_t total_allocated = 0;

    // Allocate as many buffers as possible before trace starts
    while (current_buffer_size >= min_buffer_size) {
        try {
            ReplicatedBufferConfig global_buffer_config{.size = current_buffer_size};
            DeviceLocalBufferConfig device_local_config{
                .page_size = current_buffer_size,
                .buffer_type = BufferType::DRAM,
                .bottom_up = true  // bottom_up = true (like tensor allocations)
            };
            auto buffer = MeshBuffer::create(global_buffer_config, device_local_config, mesh_device_.get());
            pre_existing_buffers.push_back(buffer);
            total_allocated += current_buffer_size;
            // Successfully allocated, try same size again
        } catch (...) {
            // Failed to allocate at this size, try smaller
            current_buffer_size /= 2;
        }
    }

    log_info(
        tt::LogTest,
        "Allocated {} buffers totaling {} bytes BEFORE trace capture",
        pre_existing_buffers.size(),
        total_allocated);

    ASSERT_GT(total_allocated, 0);

    // Begin trace capture - this starts tracking at 0
    auto trace_id = mesh_device_->begin_mesh_trace(mesh_device_->mesh_command_queue(0));

    // Record many command iterations to make the trace buffer larger
    for (uint32_t i = 0; i < 1000; i++) {
        EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), *workload, false);
    }

    // Deallocate all buffers (both pre-existing and during-trace) BEFORE ending trace
    // The high water mark should remember the during-trace allocations
    pre_existing_buffers.clear();

    log_info(tt::LogTest, "Deallocated all buffers before ending trace");

    // Try to end trace - this should detect overlap because the high water mark
    // was set from allocations made during trace (even though they're now deallocated)
    bool overlap_detected = false;
    try {
        mesh_device_->end_mesh_trace(mesh_device_->mesh_command_queue(0), trace_id);
        // If we get here, no overlap was detected
    } catch (const std::runtime_error& e) {
        std::string error_msg = e.what();
        if (error_msg.find("overlap") != std::string::npos || error_msg.find("high water mark") != std::string::npos) {
            overlap_detected = true;
        } else {
            // Re-throw unexpected errors
            throw;
        }
    }
    ASSERT_TRUE(overlap_detected) << "Overlap detected - trace buffer conflicted with allocations made during trace";
}

// A workload that bumps a per-core L1 counter once per launch, and the zeroed counters it bumps.
struct CounterWorkload {
    std::shared_ptr<MeshBuffer> counters;
    MeshWorkload workload;
};

CounterWorkload make_counter_workload(MeshDevice& mesh_device, const CoreRange& cores) {
    // One counter page per core: a height-sharded L1 buffer gives every core its counter at the same address.
    const uint32_t num_cores = cores.size();
    const uint32_t page_size = hal::get_l1_alignment();
    const uint32_t page_words = page_size / sizeof(uint32_t);
    ShardSpecBuffer shard_spec(
        CoreRangeSet(cores),
        /*shard_shape=*/{1, page_words},
        ShardOrientation::ROW_MAJOR,
        /*page_shape=*/{1, page_words},
        /*tensor2d_shape_in_pages=*/{num_cores, 1});
    auto counters = MeshBuffer::create(
        ReplicatedBufferConfig{.size = num_cores * page_size},
        DeviceLocalBufferConfig{
            .page_size = page_size,
            .buffer_type = BufferType::L1,
            .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED)},
        &mesh_device);
    EnqueueWriteMeshBuffer(
        mesh_device.mesh_command_queue(0),
        counters,
        std::vector<uint32_t>(num_cores * page_words, 0),
        /*blocking=*/true);

    Program program = CreateProgram(mesh_device);
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/misc/sub_device/local_counter_increment.cpp",
        cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = {static_cast<uint32_t>(counters->address())}});
    MeshWorkload workload;
    workload.add_program(MeshCoordinateRange(mesh_device.shape()), std::move(program));
    return {std::move(counters), std::move(workload)};
}

void expect_counts(
    MeshDevice& mesh_device, const std::shared_ptr<MeshBuffer>& counters, uint32_t num_cores, uint32_t expected) {
    const uint32_t page_words = hal::get_l1_alignment() / sizeof(uint32_t);
    for (const auto& coord : MeshCoordinateRange(mesh_device.shape())) {
        std::vector<uint32_t> pages;
        ReadShard(mesh_device.mesh_command_queue(0), pages, counters, coord);
        ASSERT_EQ(pages.size(), num_cores * page_words);
        for (uint32_t i = 0; i < num_cores; ++i) {
            EXPECT_EQ(pages[i * page_words], expected) << "chip " << coord << " core " << i;
        }
    }
}

// While CQ 1 captures a trace, CQ 0 keeps dispatching live, and both keep working after the trace is replayed. The
// first workload moves the workers off launch slot 0, so a CQ handed the trace's launch state would hang or rerun a
// stale launch message, which the counters would show.
TEST_F(MeshTraceMultiCQTestSuite, OtherCQDispatchesDuringCapture) {
    const CoreRange cores({0, 0}, {1, 1});
    auto [counters, workload] = make_counter_workload(*mesh_device_, cores);
    auto& live_cq = mesh_device_->mesh_command_queue(0);
    auto& trace_cq = mesh_device_->mesh_command_queue(1);
    uint32_t expected = 0;

    EnqueueMeshWorkload(live_cq, workload, /*blocking=*/true);
    expected++;

    auto trace_id = mesh_device_->begin_mesh_trace(trace_cq);
    EnqueueMeshWorkload(trace_cq, workload, /*blocking=*/false);
    EnqueueMeshWorkload(live_cq, workload, /*blocking=*/true);
    expected++;
    mesh_device_->end_mesh_trace(trace_cq, trace_id);

    for (int i = 0; i < 2; i++) {
        EnqueueMeshWorkload(live_cq, workload, /*blocking=*/true);
        mesh_device_->replay_mesh_trace(trace_cq, trace_id, /*blocking=*/true);
        expected += 2;
    }
    mesh_device_->release_mesh_trace(trace_id);
    expect_counts(*mesh_device_, counters, cores.size(), expected);
}

// Closing the device while a CQ is capturing drops the trace, and the device opens and runs again afterwards.
TEST_F(MeshTraceMultiCQTestSuite, CloseDuringCapture) {
    const CoreRange cores({0, 0}, {1, 1});
    {
        auto [counters, workload] = make_counter_workload(*mesh_device_, cores);
        auto& trace_cq = mesh_device_->mesh_command_queue(1);
        EnqueueMeshWorkload(trace_cq, workload, /*blocking=*/false);
        mesh_device_->begin_mesh_trace(trace_cq);
        EnqueueMeshWorkload(trace_cq, workload, /*blocking=*/false);
    }
    TearDown();
    SetUp();

    auto [counters, workload] = make_counter_workload(*mesh_device_, cores);
    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(1), workload, /*blocking=*/true);
    expect_counts(*mesh_device_, counters, cores.size(), 1);
}

// Reproduces the static CB vs. post-capture L1 allocation hazard (#62148): a trace holding a program with a large
// static CB must fail replay if a live L1 buffer is later allocated into the CB's L1 range.
TEST_F(MeshTraceTestSuite, ReplayRejectsL1BufferOverlappingStaticCircularBufferRegion) {
    auto& cq = mesh_device_->mesh_command_queue(0);
    const CoreRange cores({0, 0}, {0, 0});
    const uint32_t l1_size = mesh_device_->l1_size_per_core();
    const uint32_t l1_unreserved_base = mesh_device_->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t l1_small_size = mesh_device_->allocator()->get_bank_size(BufferType::L1_SMALL);
    const uint32_t allocatable_l1 = l1_size - l1_unreserved_base - l1_small_size;
    // Place a static CB that fills more than half of allocatable L1, then allocate an L1 buffer of more than half
    // after capture so the top-down L1 buffer must cross into the CB region.
    const uint32_t page_size = 2048;
    const uint32_t half_pages = ((allocatable_l1 / 2) / page_size) + 2;
    const uint32_t cb_size = half_pages * page_size;

    Program program = CreateProgram(*mesh_device_);
    CircularBufferConfig cb_config(cb_size, {{CBIndex::c_0, tt::DataFormat::Float16_b}});
    cb_config.set_page_size(CBIndex::c_0, page_size);
    CreateCircularBuffer(program, cores, cb_config);
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

    MeshWorkload workload;
    workload.add_program(MeshCoordinateRange(mesh_device_->shape()), std::move(program));

    EnqueueMeshWorkload(cq, workload, /*blocking=*/true);
    const auto trace_id = mesh_device_->begin_mesh_trace(cq);
    EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    mesh_device_->end_mesh_trace(cq, trace_id);

    // Replay succeeds while L1 is clear.
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));

    // Allocate an L1 buffer that lands below the static CB region's end.
    const uint32_t num_l1_banks = mesh_device_->allocator()->get_num_banks(BufferType::L1);
    auto l1_buffer = MeshBuffer::create(
        ReplicatedBufferConfig{.size = static_cast<DeviceAddr>(cb_size) * num_l1_banks},
        DeviceLocalBufferConfig{.page_size = page_size, .buffer_type = BufferType::L1},
        mesh_device_.get());
    if (trace_allocation_tracking_enabled()) {
        EXPECT_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true), std::runtime_error);
    } else {
        EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
    }

    // Releasing the colliding L1 buffer allows replay to succeed again.
    l1_buffer.reset();
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
    mesh_device_->release_mesh_trace(trace_id);
}

// Regression: trace ephemeral L1 footprints must be snapshotted at node capture time, not at end_mesh_trace(),
// so mutating the Program's CB size between EnqueueMeshWorkload() and end_mesh_trace() cannot drop CB checks.
TEST_F(MeshTraceTestSuite, ReplayRejectsL1OverlapAfterCircularBufferSizeMutatedBeforeTraceEnd) {
    auto& cq = mesh_device_->mesh_command_queue(0);
    const CoreRange cores({0, 0}, {0, 0});
    const uint32_t l1_size = mesh_device_->l1_size_per_core();
    const uint32_t l1_unreserved_base = mesh_device_->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t l1_small_size = mesh_device_->allocator()->get_bank_size(BufferType::L1_SMALL);
    const uint32_t allocatable_l1 = l1_size - l1_unreserved_base - l1_small_size;
    const uint32_t page_size = 2048;
    const uint32_t half_pages = ((allocatable_l1 / 2) / page_size) + 2;
    const uint32_t cb_size = half_pages * page_size;

    Program program = CreateProgram(*mesh_device_);
    CircularBufferConfig cb_config(cb_size, {{CBIndex::c_0, tt::DataFormat::Float16_b}});
    cb_config.set_page_size(CBIndex::c_0, page_size);
    const CBHandle cb_handle = CreateCircularBuffer(program, cores, cb_config);
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

    MeshWorkload workload;
    workload.add_program(MeshCoordinateRange(mesh_device_->shape()), std::move(program));

    EnqueueMeshWorkload(cq, workload, /*blocking=*/true);
    const auto trace_id = mesh_device_->begin_mesh_trace(cq);
    EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    // Mutating the CB total size invalidates the Program's ephemeral allocation metadata before end_mesh_trace().
    UpdateCircularBufferTotalSize(workload.get_programs().begin()->second, cb_handle, page_size);
    mesh_device_->end_mesh_trace(cq, trace_id);

    const uint32_t num_l1_banks = mesh_device_->allocator()->get_num_banks(BufferType::L1);
    auto l1_buffer = MeshBuffer::create(
        ReplicatedBufferConfig{.size = static_cast<DeviceAddr>(cb_size) * num_l1_banks},
        DeviceLocalBufferConfig{.page_size = page_size, .buffer_type = BufferType::L1},
        mesh_device_.get());
    if (trace_allocation_tracking_enabled()) {
        EXPECT_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true), std::runtime_error);
    } else {
        EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
    }

    l1_buffer.reset();
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
    mesh_device_->release_mesh_trace(trace_id);
}

// Mid-capture L1 buffer overlapping an earlier traced node's static CB region: allowed by default (opt-in check),
// rejected on replay when TT_METAL_TRACE_ALLOC_TRACKING=1 until the overlapping buffer is released.
TEST_F(MeshTraceTestSuite, ReplayMidCaptureL1BufferOverlappingEarlierStaticCircularBufferRegion) {
    auto& cq = mesh_device_->mesh_command_queue(0);
    const CoreRange cores({0, 0}, {0, 0});
    const uint32_t l1_size = mesh_device_->l1_size_per_core();
    const uint32_t l1_unreserved_base = mesh_device_->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t l1_small_size = mesh_device_->allocator()->get_bank_size(BufferType::L1_SMALL);
    const uint32_t allocatable_l1 = l1_size - l1_unreserved_base - l1_small_size;
    const uint32_t page_size = 2048;
    const uint32_t half_pages = ((allocatable_l1 / 2) / page_size) + 2;
    const uint32_t cb_size = half_pages * page_size;

    Program cb_program = CreateProgram(*mesh_device_);
    CircularBufferConfig cb_config(cb_size, {{CBIndex::c_0, tt::DataFormat::Float16_b}});
    cb_config.set_page_size(CBIndex::c_0, page_size);
    CreateCircularBuffer(cb_program, cores, cb_config);
    CreateKernel(
        cb_program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

    Program follow_up_program = CreateProgram(*mesh_device_);
    CreateKernel(
        follow_up_program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

    MeshWorkload cb_workload;
    cb_workload.add_program(MeshCoordinateRange(mesh_device_->shape()), std::move(cb_program));
    MeshWorkload follow_up_workload;
    follow_up_workload.add_program(MeshCoordinateRange(mesh_device_->shape()), std::move(follow_up_program));

    EnqueueMeshWorkload(cq, cb_workload, /*blocking=*/true);
    EnqueueMeshWorkload(cq, follow_up_workload, /*blocking=*/true);

    const uint32_t num_l1_banks = mesh_device_->allocator()->get_num_banks(BufferType::L1);
    const auto trace_id = mesh_device_->begin_mesh_trace(cq);
    EnqueueMeshWorkload(cq, cb_workload, /*blocking=*/false);
    // Allocate an L1 buffer mid-capture that overlaps cb_workload's static CB region and survives past end_mesh_trace.
    auto mid_capture_l1_buffer = MeshBuffer::create(
        ReplicatedBufferConfig{.size = static_cast<DeviceAddr>(cb_size) * num_l1_banks},
        DeviceLocalBufferConfig{.page_size = page_size, .buffer_type = BufferType::L1},
        mesh_device_.get());
    EnqueueMeshWorkload(cq, follow_up_workload, /*blocking=*/false);
    mesh_device_->end_mesh_trace(cq, trace_id);

    if (trace_allocation_tracking_enabled()) {
        EXPECT_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true), std::runtime_error);
    } else {
        EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
    }

    mid_capture_l1_buffer.reset();
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
    mesh_device_->release_mesh_trace(trace_id);
}

TEST_F(MeshTraceTestSuite, ReplayAllowsAcknowledgedCorruptibleL1OverlappingStaticCircularBuffer) {
    if (!trace_allocation_tracking_enabled()) {
        GTEST_SKIP() << "Requires TT_METAL_TRACE_ALLOC_TRACKING=1";
    }
    auto& cq = mesh_device_->mesh_command_queue(0);
    const CoreRange cores({0, 0}, {0, 0});
    const uint32_t l1_size = mesh_device_->l1_size_per_core();
    const uint32_t l1_unreserved_base = mesh_device_->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t l1_small_size = mesh_device_->allocator()->get_bank_size(BufferType::L1_SMALL);
    const uint32_t allocatable_l1 = l1_size - l1_unreserved_base - l1_small_size;
    const uint32_t page_size = 2048;
    const uint32_t half_pages = ((allocatable_l1 / 2) / page_size) + 2;
    const uint32_t cb_size = half_pages * page_size;

    Program cb_program = CreateProgram(*mesh_device_);
    CircularBufferConfig cb_config(cb_size, {{CBIndex::c_0, tt::DataFormat::Float16_b}});
    cb_config.set_page_size(CBIndex::c_0, page_size);
    CreateCircularBuffer(cb_program, cores, cb_config);
    CreateKernel(
        cb_program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

    MeshWorkload cb_workload;
    cb_workload.add_program(MeshCoordinateRange(mesh_device_->shape()), std::move(cb_program));
    EnqueueMeshWorkload(cq, cb_workload, /*blocking=*/true);

    const uint32_t num_l1_banks = mesh_device_->allocator()->get_num_banks(BufferType::L1);
    const auto trace_id = mesh_device_->begin_mesh_trace(cq);
    EnqueueMeshWorkload(cq, cb_workload, /*blocking=*/false);
    auto mid_capture_l1_buffer = MeshBuffer::create(
        ReplicatedBufferConfig{.size = static_cast<DeviceAddr>(cb_size) * num_l1_banks},
        DeviceLocalBufferConfig{.page_size = page_size, .buffer_type = BufferType::L1},
        mesh_device_.get());
    mesh_device_->end_mesh_trace(cq, trace_id);

    // Unacknowledged overlapping L1 buffer fails replay.
    EXPECT_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true), std::runtime_error);

    // Explicitly acknowledging the buffer as corruptible allows replay to proceed.
    ASSERT_TRUE(mid_capture_l1_buffer->unique_id().has_value());
    trace_allocation_tracker::remove_unsafe_tracked_id(mesh_device_.get(), *mid_capture_l1_buffer->unique_id());
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
    mid_capture_l1_buffer.reset();

    // An overlapping L1 buffer allocated inside a corruptible_allocation_scope is also allowed.
    trace_allocation_tracker::push_corruptible_allocation_scope(mesh_device_.get());
    auto scoped_corruptible_l1 = MeshBuffer::create(
        ReplicatedBufferConfig{.size = static_cast<DeviceAddr>(cb_size) * num_l1_banks},
        DeviceLocalBufferConfig{.page_size = page_size, .buffer_type = BufferType::L1},
        mesh_device_.get());
    trace_allocation_tracker::pop_corruptible_allocation_scope(mesh_device_.get());
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));

    scoped_corruptible_l1.reset();
    mesh_device_->release_mesh_trace(trace_id);
}

TEST_F(MeshTraceTestSuite, ReplayAllowsCorruptibleHybridPerCoreL1OverlappingStaticCircularBuffer) {
    if (!trace_allocation_tracking_enabled()) {
        GTEST_SKIP() << "Requires TT_METAL_TRACE_ALLOC_TRACKING=1 at process startup";
    }
    if (mesh_device_->allocator_impl()->get_config().allocator_mode != AllocatorMode::HYBRID) {
        GTEST_SKIP() << "Requires TT_METAL_ALLOCATOR_MODE_HYBRID=1";
    }
    const auto grid = mesh_device_->compute_with_storage_grid_size();
    if (grid.x < 2 || mesh_device_->impl().get_devices().empty()) {
        GTEST_SKIP() << "Requires two worker cores and a local device";
    }
    const CoreCoord target_core{0, 0};
    const CoreCoord disjoint_core{1, 0};
    const CoreRange target_range(target_core, target_core);
    auto& cq = mesh_device_->mesh_command_queue(0);
    const uint32_t l1_base = mesh_device_->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t allocatable_l1 =
        mesh_device_->l1_size_per_core() - l1_base - mesh_device_->allocator()->get_bank_size(BufferType::L1_SMALL);
    constexpr uint32_t page_size = 2048;
    const uint32_t num_pages = ((allocatable_l1 / 2) / page_size) + 2;
    const uint32_t cb_size = num_pages * page_size;

    Program program = CreateProgram(*mesh_device_);
    CircularBufferConfig cb_config(cb_size, {{CBIndex::c_0, tt::DataFormat::Float16_b}});
    cb_config.set_page_size(CBIndex::c_0, page_size);
    CreateCircularBuffer(program, target_range, cb_config);
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        target_range,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    MeshWorkload workload;
    workload.add_program(MeshCoordinateRange(mesh_device_->shape()), std::move(program));
    EnqueueMeshWorkload(cq, workload, /*blocking=*/true);
    const auto trace_id = mesh_device_->begin_mesh_trace(cq);
    auto release_trace = ttsl::make_cleanup([&] { mesh_device_->release_mesh_trace(trace_id); });
    EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    mesh_device_->end_mesh_trace(cq, trace_id);
    const auto trace = mesh_device_->get_mesh_trace(trace_id);
    ASSERT_NE(trace, nullptr);
    ASSERT_NE(trace->desc, nullptr);
    const auto& regions = trace->desc->ephemeral_l1_footprints.regions;
    ASSERT_EQ(regions.size(), 1u);
    const auto& cb_region = regions.front();
    ASSERT_EQ(cb_region.end - cb_region.begin, cb_size);
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));

    auto make_per_core_buffer = [&](const CoreCoord& core) {
        const ShardSpecBuffer shard(
            CoreRangeSet(CoreRange(core, core)), {num_pages, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {num_pages, 1});
        auto args = BufferShardingArgs(shard, TensorMemoryLayout::HEIGHT_SHARDED);
        experimental::per_core_allocation::set_per_core_allocation(args, true);
        return MeshBuffer::create(
            ReplicatedBufferConfig{.size = cb_size},
            DeviceLocalBufferConfig{.page_size = page_size, .buffer_type = BufferType::L1, .sharding_args = args},
            mesh_device_.get());
    };
    auto expect_overlap_and_filter = [&](const MeshBuffer& buffer, const CoreCoord& core, bool excluded) {
        ASSERT_TRUE(experimental::per_core_allocation::is_per_core_allocation(buffer));
        ASSERT_EQ(buffer.aligned_size_per_bank(), cb_size);
        for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
            if (!mesh_device_->impl().is_local(coord)) {
                continue;
            }
            auto* device = mesh_device_->impl().get_device(coord);
            const auto address = experimental::per_core_allocation::get_per_core_address(buffer, coord, core);
            ASSERT_LT(address, cb_region.end) << "device " << coord;
            ASSERT_GT(address + cb_size, cb_region.begin) << "device " << coord;
            const auto& bank_ids = device->allocator()->get_bank_ids_from_logical_core(BufferType::L1, core);
            ASSERT_FALSE(bank_ids.empty());
            const std::pair<DeviceAddr, DeviceAddr> allocation{address, address + cb_size};
            const auto& allocator = device->allocator_impl();
            EXPECT_THAT(
                allocator->get_l1_per_core_allocations(bank_ids.front(), /*exclude_corruptible=*/false),
                ::testing::Contains(allocation));
            const auto filtered =
                allocator->get_l1_per_core_allocations(bank_ids.front(), /*exclude_corruptible=*/true);
            if (excluded) {
                EXPECT_THAT(filtered, ::testing::Not(::testing::Contains(allocation)));
            } else {
                EXPECT_THAT(filtered, ::testing::Contains(allocation));
            }
        }
    };
    const auto expect_rejection = [&] {
        EXPECT_THAT(
            [&] { mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true); },
            ::testing::ThrowsMessage<std::runtime_error>(::testing::AllOf(
                ::testing::HasSubstr("Trace replay static CB/DFB/scratchpad region"),
                ::testing::HasSubstr("per-core L1 allocation"))));
    };

    // Equal numerical ranges on another bank must remain live and unacknowledged.
    auto disjoint = make_per_core_buffer(disjoint_core);
    expect_overlap_and_filter(*disjoint, disjoint_core, /*excluded=*/false);
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));

    auto overlapping = make_per_core_buffer(target_core);
    expect_overlap_and_filter(*overlapping, target_core, /*excluded=*/false);
    expect_rejection();
    ASSERT_TRUE(overlapping->unique_id().has_value());
    trace_allocation_tracker::remove_unsafe_tracked_id(mesh_device_.get(), *overlapping->unique_id());
    expect_overlap_and_filter(*overlapping, target_core, /*excluded=*/true);
    expect_overlap_and_filter(*disjoint, disjoint_core, /*excluded=*/false);
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
    overlapping.reset();

    std::shared_ptr<MeshBuffer> scoped;
    {
        trace_allocation_tracker::push_corruptible_allocation_scope(mesh_device_.get());
        auto pop_scope =
            ttsl::make_cleanup([&] { trace_allocation_tracker::pop_corruptible_allocation_scope(mesh_device_.get()); });
        scoped = make_per_core_buffer(target_core);
    }
    expect_overlap_and_filter(*scoped, target_core, /*excluded=*/true);
    expect_overlap_and_filter(*disjoint, disjoint_core, /*excluded=*/false);
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
    scoped.reset();

    auto replacement = make_per_core_buffer(target_core);
    expect_overlap_and_filter(*replacement, target_core, /*excluded=*/false);
    expect_rejection();
    replacement.reset();
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
}

TEST_F(MeshTraceTestSuite, ReplayRejectsBufferOnlyCoreClaimedAfterCaptureAndRecovers) {
    if (!trace_allocation_tracking_enabled()) {
        GTEST_SKIP() << "Requires TT_METAL_TRACE_ALLOC_TRACKING=1 at process startup";
    }
    auto& context = mesh_device_->impl().metal_context();
    const auto& cluster = context.get_cluster();
    if (!context.rtoptions().get_fast_dispatch() ||
        (!cluster.is_ubb_galaxy() && cluster.arch() != tt::ARCH::BLACKHOLE)) {
        GTEST_SKIP() << "Service-core claims require fast dispatch on Blackhole or UBB Galaxy";
    }
    const auto& local_devices = mesh_device_->impl().get_devices();
    if (local_devices.empty()) {
        GTEST_SKIP() << "Requires a local device";
    }
    auto* device = local_devices.front();
    auto& svc = context.get_service_core_manager();
    const auto grid = mesh_device_->compute_with_storage_grid_size();
    std::vector<CoreCoord> claimable_cores;
    try {
        claimable_cores = svc.get_claimable_cores(device);
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find("No claimable dispatch-column cores") == std::string::npos) {
            throw;
        }
        GTEST_SKIP() << error.what();
    }
    std::optional<CoreCoord> receiver_core;
    for (const auto& core : claimable_cores) {
        if (core.x < grid.x && core.y < grid.y) {
            receiver_core = core;
            break;
        }
    }
    if (!receiver_core.has_value()) {
        GTEST_SKIP() << "No claimable service core inside worker grid";
    }
    std::optional<CoreCoord> kernel_core;
    for (uint32_t y = 0; y < grid.y && !kernel_core.has_value(); ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            const CoreCoord core{x, y};
            if (core != *receiver_core) {
                kernel_core = core;
                break;
            }
        }
    }
    if (!kernel_core.has_value()) {
        GTEST_SKIP() << "Requires a kernel core distinct from the buffer-only destination";
    }

    Program program = CreateProgram(*mesh_device_);
    CircularBufferConfig cb_config(2048, {{CBIndex::c_0, tt::DataFormat::Float16_b}});
    cb_config.set_page_size(CBIndex::c_0, 2048);
    CreateCircularBuffer(program, CoreRange(*receiver_core, *receiver_core), cb_config);
    // The destination is absent from kernel placement, so only buffer metadata can record it.
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        *kernel_core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    MeshWorkload workload;
    workload.add_program(MeshCoordinateRange(mesh_device_->shape()), std::move(program));
    auto& cq = mesh_device_->mesh_command_queue(0);
    EnqueueMeshWorkload(cq, workload, /*blocking=*/true);
    const auto trace_id = mesh_device_->begin_mesh_trace(cq);
    auto release_trace = ttsl::make_cleanup([&] { mesh_device_->release_mesh_trace(trace_id); });
    EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    mesh_device_->end_mesh_trace(cq, trace_id);
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));

    {
        svc.claim(device, {*receiver_core});
        auto release_core = ttsl::make_cleanup([&] { svc.release(device, {*receiver_core}); });
        EXPECT_THAT(
            [&] { mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true); },
            ::testing::ThrowsMessage<std::runtime_error>(::testing::AllOf(
                ::testing::HasSubstr("Trace replay targets core"), ::testing::HasSubstr("claimed as a service core"))));
    }
    EXPECT_NO_THROW(mesh_device_->replay_mesh_trace(cq, trace_id, /*blocking=*/true));
}

}  // namespace
}  // namespace tt::tt_metal::distributed::test
