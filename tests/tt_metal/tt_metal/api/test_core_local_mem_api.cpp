// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <vector>
#include <random>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "command_queue_fixture.hpp"
#include "context/metal_context.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "gtest/gtest.h"
#include "tt-metalium/mesh/mesh_device.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>

namespace test_core_local_mem_api_ns {

void RunTest(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    const tt::tt_metal::CoreCoord core = {0, 0};
    tt::tt_metal::distributed::MeshWorkload workload;

    auto zero_coord = tt::tt_metal::distributed::MeshCoordinate(0, 0);
    auto device_range = tt::tt_metal::distributed::MeshCoordinateRange(zero_coord, zero_coord);

    auto& mc = tt::tt_metal::MetalContext::instance();

    uint32_t unreserved_addr = mc.hal().get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED);
    uint32_t alignment = mc.hal().get_alignment(tt::tt_metal::HalMemType::L1);

    // Ensure no regressions with the new API
    uint32_t cycles_addr = unreserved_addr + 0;
    uint32_t src_addr = std::max(
        (uint32_t)(unreserved_addr + alignment),
        (uint32_t)(unreserved_addr + (2 * sizeof(uint64_t))));  // two 64 bit cycle counters
    uint32_t num_bytes = (128 * 1024 * sizeof(uint32_t));       // 512KB
    uint32_t num_iterations = 1000;

    // Try using the memory API with the NoC API to send random data to the neighbor core
    tt::tt_metal::CoreCoord neighbor_core{core.x + 1, core.y};
    auto neighbor_virtual_core = mesh_device->worker_core_from_logical_core(neighbor_core);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<uint32_t> dist(0, UINT32_MAX);
    uint32_t pattern = dist(gen);

    using namespace tt::tt_metal;
    const KernelSpecName KERNEL{"core_local_mem_api"};
    ProgramSpec spec{
        .name = "core_local_mem_api",
        .kernels = {KernelSpec{
            .unique_id = KERNEL,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/core_local_mem_api.cpp",
            .num_threads = 1,
            .compile_time_args =
                {{"cycles_addr", cycles_addr},
                 {"src_addr", src_addr},
                 {"num_bytes", num_bytes},
                 {"num_iterations", num_iterations},
                 {"neighbor_worker_core_x", static_cast<uint32_t>(neighbor_virtual_core.x)},
                 {"neighbor_worker_core_y", static_cast<uint32_t>(neighbor_virtual_core.y)},
                 {"pattern", pattern}},
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                            .noc = tt::tt_metal::NOC::NOC_0,
                        },
                },
        }},
        .work_units = {WorkUnitSpec{
            .name = "main", .kernels = {KERNEL}, .target_nodes = NodeCoord{core.x, core.y}}},
    };
    tt::tt_metal::Program program = Program(*mesh_device, spec);
    program.set_program_run_args(ProgramRunArgs{.kernel_run_args = {{.kernel = KERNEL}}});
    workload.add_program(device_range, std::move(program));

    tt::tt_metal::distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), workload, true);

    uint64_t cycles_elapsed = 0;
    auto virtual_core = mesh_device->worker_core_from_logical_core(core);
    const auto device_id = mesh_device->get_device_ids()[0];
    mc.get_cluster().read_core(&cycles_elapsed, sizeof(uint64_t), tt_cxy_pair(device_id, virtual_core), cycles_addr);

    uint64_t cycles_elapsed_legacy_api = 0;
    mc.get_cluster().read_core(
        &cycles_elapsed_legacy_api,
        sizeof(uint64_t),
        tt_cxy_pair(device_id, virtual_core),
        cycles_addr + sizeof(uint64_t));

    uint64_t total_bytes = (uint64_t)num_bytes * num_iterations;

    double bytes_per_cycle = (double)total_bytes / (double)cycles_elapsed;
    double bytes_per_cycle_legacy_api = (double)total_bytes / (double)cycles_elapsed_legacy_api;

    double speedup = bytes_per_cycle_legacy_api / bytes_per_cycle;
    // Ensure no differences greater than 0.5% (relaxed from 0.05% due to runner timing jitter)
    ASSERT_LT(std::abs(speedup - 1.0), 0.005);

    log_info(
        tt::LogTest,
        "Read Test: Num Bytes / Iteration: {}, Iterations: {}, Cycles: {}, Bytes/Cycle: {:.4f}, Bytes/Cycle (Legacy "
        "API): {:.4f}",
        num_bytes,
        num_iterations,
        cycles_elapsed,
        bytes_per_cycle,
        bytes_per_cycle_legacy_api);

    // Verify data is the pattern
    std::vector<uint32_t> data(num_bytes / sizeof(uint32_t), 0);
    std::vector<uint32_t> expected_data(num_bytes / sizeof(uint32_t));
    std::iota(expected_data.begin(), expected_data.end(), pattern);
    mc.get_cluster().read_core(data.data(), num_bytes, tt_cxy_pair(device_id, virtual_core), src_addr);
    ASSERT_EQ(data, expected_data);

    // Verify neighbor core received the data
    mc.get_cluster().read_core(data.data(), num_bytes, tt_cxy_pair(device_id, neighbor_virtual_core), src_addr);
    ASSERT_EQ(data, expected_data);
}

}  // namespace test_core_local_mem_api_ns

namespace tt::tt_metal {

// DISABLED: timing assertion flaky on N300-viommu runners — tolerance relaxed to 0.5% in
// PR #45624 (2026-05-29) but still failing (0.545%). Pending codeowner fix; see
// https://github.com/tenstorrent/tt-metal/actions/runs/26685226265/job/78652589121
TEST_F(UnitMeshCQSingleCardSharedFixture, DISABLED_TestSimpleL1Read) {
    // The kernel compares the cycle counts of raw-pointer and CoreLocalMem L1 reads, which it measures with
    // c_tensix_core::read_wall_clock().
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Skipped on Quasar: the kernel of this test times its L1 reads with "
                        "c_tensix_core::read_wall_clock(), which exists only in the Wormhole/Blackhole (tt-1xx) "
                        "kernel headers; the Quasar (tt-2xx) headers have no c_tensix_core.";
    }
    for (auto& mesh_device : devices_) {
        const auto grid = mesh_device->compute_with_storage_grid_size();
        if (grid.x < 2) {
            GTEST_SKIP() << "Needs a compute grid at least 2 cores wide (the kernel sends to core (1, 0)); this "
                            "device has "
                         << grid.x << "x" << grid.y << ".";
        }
        test_core_local_mem_api_ns::RunTest(mesh_device.get());
    }
}

}  // namespace tt::tt_metal
