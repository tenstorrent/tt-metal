// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <fmt/base.h>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "mesh_dispatch_fixture.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "gtest/gtest.h"
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include "tt_metal/test_utils/deprecated/tensor.hpp"
#include <tt-umd/types/arch.hpp>
#include "impl/data_format/bfloat16_utils.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>

using namespace tt;

namespace tt::tt_metal {

namespace unit_tests_common::dram::test_dram_to_l1_multicast {

struct DRAMtoL1MulticastConfig {
    std::uint32_t dest_buffer_addr;
    std::uint32_t target_grid_offset;
    std::string kernel_file;
    CoreCoord exclude_start;
    CoreCoord exclude_direction;
};

bool dram_to_l1_multicast(
    tt::tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const DRAMtoL1MulticastConfig& cfg) {
    bool pass = true;

    distributed::MeshWorkload workload;
    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    CoreCoord core = {0, 0};
    uint32_t single_tile_size = 2 * 1024;
    uint32_t num_tiles = 1;
    uint32_t dram_buffer_size =
        single_tile_size * num_tiles;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels

    uint32_t local_buffer_addr = 200 * 1024;

    // same address as local_buffer
    // Note: src will NOT write into its dst buffer address
    // since we are not setting NOC_CMD_BRCST_SRC_INCLUDE
    uint32_t dest_buffer_addr = 200 * 1024;

    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = dram_buffer_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size};
    auto dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t dram_buffer_addr = dram_buffer->address();


    CoreCoord core_start = {0, 0};
    // Only worker cores: the full logical grid also holds the fast dispatch cores, whose L1 the
    // multicast would overwrite.
    CoreCoord grid_size = mesh_device->compute_with_storage_grid_size();
    CoreCoord core_end = {core_start.x + (grid_size.x - 1), core_start.y + (grid_size.y - 1)};
    auto core_start_physical = mesh_device->worker_core_from_logical_core(core_start);
    auto core_end_physical = mesh_device->worker_core_from_logical_core(core_end);
    auto core_exclude_physical = mesh_device->worker_core_from_logical_core(cfg.exclude_start);
    auto num_dests = (grid_size.x * grid_size.y) - cfg.target_grid_offset;
    // calculate number of destination cores, taking exluded ones into account
    if (cfg.exclude_start.x != 0 || cfg.exclude_start.y != 0) {
        auto num_x = cfg.exclude_direction.x == 1 ? grid_size.x - cfg.exclude_start.x : cfg.exclude_start.x + 1;
        auto num_y = cfg.exclude_direction.y == 1 ? grid_size.y - cfg.exclude_start.y : cfg.exclude_start.y + 1;
        num_dests = (grid_size.x * grid_size.y) - num_x * num_y - cfg.target_grid_offset;
    }
    // Wormhole/Blackhole take the rectangle far-corner first, and a plain multicast may span the sender: the NoC
    // skips it and num_dests leaves it out.
    CoreCoord mcast_first_physical = core_end_physical;
    CoreCoord mcast_second_physical = core_start_physical;
    // Quasar's NoC tracks one ack per core in the (start, end) rectangle, so the corners must be ordered start <= end
    // and num_dests must equal the cores in the rectangle. The sender may be inside it only with MCAST_INCL_SRC.
    const bool is_quasar = mesh_device->arch() == tt::ARCH::QUASAR;
    const bool sender_in_rectangle = cfg.target_grid_offset == 0;
    if (is_quasar) {
        CoreCoord rect_start = core_start;
        if (!sender_in_rectangle) {
            // The sender is logical (0, 0): leave its column out of the rectangle.
            rect_start = {core_start.x + 1, core_start.y};
            num_dests = (grid_size.x - 1) * grid_size.y;
        }
        mcast_first_physical = mesh_device->worker_core_from_logical_core(rect_start);
        mcast_second_physical = core_end_physical;
    }
    log_debug(LogTest, "Start = {}, {}", core_start_physical.x, core_start_physical.y);
    log_debug(LogTest, "End = {}, {}", core_end_physical.x, core_end_physical.y);
    log_debug(LogTest, "Exclude = {}, {}", core_exclude_physical.x, core_exclude_physical.y);
    const KernelSpecName kernel_name{"mcast_reader"};
    KernelSpec mcast_reader_spec{
        .unique_id = kernel_name,
        .source = cfg.kernel_file,
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src_addr",
                  "bank_id",
                  "src_buffer_size",
                  "local_addr",
                  "dst_addr",
                  "dst_noc_x_start",
                  "dst_noc_y_start",
                  "dst_noc_x_end",
                  "dst_noc_y_end",
                  "num_dests"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default}},
    };
    WorkUnitSpec work_unit{
        .name = "mcast_reader_wu",
        .kernels = {kernel_name},
        .target_nodes = core,
    };
    ProgramSpec spec{
        .name = "dram_to_l1_multicast",
        .kernels = {mcast_reader_spec},
        .work_units = {work_unit},
    };
    Program program = Program(*mesh_device, spec);

    SHAPE shape = {1, 1, 32, 32};
    tt::deprecated::Tensor<bfloat16> tensor = tt::deprecated::initialize_tensor<bfloat16>(
        shape, tt::deprecated::Initialize::RANDOM, 0, 100, std::chrono::system_clock::now().time_since_epoch().count());
    auto activations = pack_bfloat16_vec_into_uint32_vec(tensor.get_values());
    fixture->WriteBuffer(mesh_device, dram_buffer, activations);

    // Note: exclude src from acks, since we are not setting NOC_CMD_BRCST_SRC_INCLUDE
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = kernel_name,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            core,
            {{"src_addr", dram_buffer_addr},
             {"bank_id", 0u},
             {"src_buffer_size", dram_buffer_size},
             {"local_addr", local_buffer_addr},
             {"dst_addr", dest_buffer_addr},
             {"dst_noc_x_start", static_cast<uint32_t>(mcast_first_physical.x)},
             {"dst_noc_y_start", static_cast<uint32_t>(mcast_first_physical.y)},
             {"dst_noc_x_end", static_cast<uint32_t>(mcast_second_physical.x)},
             {"dst_noc_y_end", static_cast<uint32_t>(mcast_second_physical.y)},
             {"num_dests", static_cast<uint32_t>(num_dests)}}),
    }};
    program.set_program_run_args(run_args);
    workload.add_program(device_range, std::move(program));

    log_debug(LogTest, "Launching kernels");
    fixture->RunProgram(mesh_device, workload);
    log_debug(LogTest, "Kernels done");

    for (int i = 0; i < grid_size.y; i++) {
        for (int j = 0; j < grid_size.x; j++) {
            // don't compare on skipped cores
            if (((cfg.exclude_direction.x == 0 && j <= cfg.exclude_start.x) ||
                 (cfg.exclude_direction.x == 1 && j >= cfg.exclude_start.x)) &&
                ((cfg.exclude_direction.y == 0 && i <= cfg.exclude_start.y) ||
                 (cfg.exclude_direction.y == 1 && i >= cfg.exclude_start.y))) {
                log_debug(
                    tt::LogTest, "Skipping core {},{}", j, i);  // debug print to verify we don't skip unnecessary cores
                continue;
            }
            if (is_quasar && !sender_in_rectangle && j == 0) {
                continue;  // the sender's column is not in the Quasar rectangle
            }
            CoreCoord dest_core = {(std::size_t)core_start.x + j, (std::size_t)core_start.y + i};
            std::vector<uint32_t> dest_core_data;
            slow_dispatch::ReadFromL1(*mesh_device, dest_core, dest_buffer_addr, dram_buffer_size, dest_core_data);
            auto dest_core_data_unpacked = unpack_uint32_vec_into_bfloat16_vec(dest_core_data);
            pass &= (dest_core_data_unpacked == tensor.get_values());
            if (not(dest_core_data_unpacked == tensor.get_values())) {
                log_info(LogTest, "Mismatch on core {}, {}", dest_core.x, dest_core.y);
                print_vec_of_bfloat16(dest_core_data_unpacked, 1, "Result");
            }
        }
    }
    return pass;
}
}  // namespace unit_tests_common::dram::test_dram_to_l1_multicast

TEST_F(MeshDispatchFixture, TensixDRAMtoL1Multicast) {
    unit_tests_common::dram::test_dram_to_l1_multicast::DRAMtoL1MulticastConfig test_config = {
        .dest_buffer_addr = 200 * 1024,
        .target_grid_offset = 1,
        .kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_to_l1_multicast.cpp",
    };

    for (const auto& mesh_device : devices_) {
        if (mesh_device->arch() == tt::ARCH::QUASAR && mesh_device->compute_with_storage_grid_size().x < 2) {
            GTEST_SKIP() << "On Quasar a multicast without MCAST_INCL_SRC needs a rectangle that excludes the sender; "
                            "this device has a single worker column.";
        }
        ASSERT_TRUE(
            unit_tests_common::dram::test_dram_to_l1_multicast::dram_to_l1_multicast(this, mesh_device, test_config));
    }
}
TEST_F(MeshDispatchFixture, TensixDRAMtoL1MulticastLoopbackSrc) {
    unit_tests_common::dram::test_dram_to_l1_multicast::DRAMtoL1MulticastConfig test_config = {
        .dest_buffer_addr = 500 * 1024,
        .target_grid_offset = 0,
        .kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_to_l1_multicast_include_src.cpp",
    };

    for (const auto& mesh_device : devices_) {
        ASSERT_TRUE(
            unit_tests_common::dram::test_dram_to_l1_multicast::dram_to_l1_multicast(this, mesh_device, test_config));
    }
}

}  // namespace tt::tt_metal
