// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdint>
#include <sys/types.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <map>
#include <set>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-metalium/workload/program.hpp>
#include "impl/buffers/semaphore.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-umd/types/core_coordinates.hpp>

using std::vector;
using namespace tt;
using namespace tt::tt_metal;

namespace unit_tests::initialize_semaphores {

void initialize_program(
    const std::shared_ptr<distributed::MeshDevice>& /*mesh_device*/,
    distributed::MeshWorkload& workload,
    const CoreRange& core_range) {
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    auto& program = workload.get_programs().at(device_range);

    uint32_t single_tile_size = tt::tile_size(tt::DataFormat::Float16_b);
    uint32_t num_tiles = 2048;

    uint32_t src0_cb_index = tt::CBIndex::c_0;
    uint32_t num_input_tiles = 8;
    tt_metal::CircularBufferConfig cb_src0_config =
        tt_metal::CircularBufferConfig(num_input_tiles * single_tile_size, {{src0_cb_index, tt::DataFormat::Float16_b}})
            .set_page_size(src0_cb_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core_range, cb_src0_config);

    uint32_t ouput_cb_index = tt::CBIndex::c_16;
    uint32_t num_output_tiles = 1;
    tt_metal::CircularBufferConfig cb_output_config =
        tt_metal::CircularBufferConfig(
            num_output_tiles * single_tile_size, {{ouput_cb_index, tt::DataFormat::Float16_b}})
            .set_page_size(ouput_cb_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core_range, cb_output_config);

    tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_push_4.cpp",
        core_range,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = tt_metal::NOC::RISCV_1_default});

    tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        core_range,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default});

    vector<uint32_t> compute_kernel_args = {
        uint(num_tiles)  // per_core_tile_cnt
    };

    tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_3m.cpp",
        core_range,
        tt_metal::ComputeConfig{.compile_args = compute_kernel_args});
}

void create_and_read_max_num_semaphores(
    std::shared_ptr<distributed::MeshDevice> mesh_device,
    distributed::MeshWorkload& workload,
    const CoreRange& core_range) {
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    auto& program = workload.get_programs().at(device_range);
    std::vector<uint32_t> golden;
    for (uint32_t i = 0; i < tt::tt_metal::NUM_SEMAPHORES; i++) {
        uint32_t initial_value = i;
        auto semaphore_id = tt_metal::CreateSemaphore(program, core_range, initial_value);
        golden.push_back(initial_value);
        ASSERT_TRUE(semaphore_id == i);
    }
    tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        core_range,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = tt_metal::NOC::RISCV_1_default});

    distributed::EnqueueMeshWorkload(cq, workload, false);

    for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
        for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
            auto logical_core = CoreCoord{x, y};
            std::vector<uint32_t> res;
            for (uint32_t i = 0; i < tt::tt_metal::NUM_SEMAPHORES; i++) {
                std::vector<uint32_t> single_val;
                uint32_t semaphore_addr =
                    workload.get_sem_base_addr(mesh_device, logical_core, CoreType::WORKER) +
                    (tt::tt_metal::MetalContext::instance().hal().get_alignment(tt::tt_metal::HalMemType::L1) * i);
                uint32_t semaphore_size = sizeof(uint32_t);
                slow_dispatch::ReadFromL1(*mesh_device, logical_core, semaphore_addr, semaphore_size, single_val);
                ASSERT_TRUE(single_val.size() == 1);
                res.push_back(single_val.at(0));
            }
            ASSERT_TRUE(res == golden);
        }
    }
}

void try_creating_more_than_max_num_semaphores(
    std::shared_ptr<distributed::MeshDevice> mesh_device,
    distributed::MeshWorkload& workload,
    const CoreRange& core_range) {
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    auto& program = workload.get_programs().at(device_range);
    create_and_read_max_num_semaphores(std::move(mesh_device), workload, core_range);
    std::cout << "created max num semaphores" << std::endl;
    constexpr static uint32_t val = 5;
    ASSERT_ANY_THROW(tt_metal::CreateSemaphore(program, core_range, val));
}

void try_creating_semaphores_out_of_bounds(
    const std::shared_ptr<distributed::MeshDevice>& /*mesh_device*/, distributed::MeshWorkload& workload) {
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    // Get mesh dimensions and use an out-of-bounds coordinate
    CoreRange core_range({0, 0}, {0, 20});
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    auto& program = workload.get_programs().at(device_range);
    constexpr static uint32_t val = 5;
    ASSERT_ANY_THROW(tt_metal::CreateSemaphore(program, core_range, val));
}

}  // namespace unit_tests::initialize_semaphores

namespace tt::tt_metal {

TEST_F(MeshDeviceFixture, TensixInitializeLegalSemaphores) {
    for (auto& device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        tt_metal::Program program = tt_metal::CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        CoreRange core_range({0, 0}, {1, 1});
        unit_tests::initialize_semaphores::create_and_read_max_num_semaphores(device, workload, core_range);
    }
}

TEST_F(MeshDeviceFixture, TensixInitializeIllegalSemaphores) {
    for (auto& device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        tt_metal::Program program = tt_metal::CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        CoreRange core_range({0, 0}, {1, 1});
        unit_tests::initialize_semaphores::try_creating_semaphores_out_of_bounds(device, workload);
        unit_tests::initialize_semaphores::try_creating_more_than_max_num_semaphores(device, workload, core_range);
    }
}

TEST_F(MeshDeviceFixture, TensixCreateMultipleSemaphoresOnSameCore) {
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    tt_metal::Program program = tt_metal::CreateProgram(*this->devices_[0]);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);

    CoreCoord core0(0, 0);
    uint32_t sem0_id = tt_metal::CreateSemaphore(program_, core0, 0);

    CoreCoord core1(4, 0);
    uint32_t sem1_id = tt_metal::CreateSemaphore(program_, core1, 1);

    CoreRange core_range({1, 0}, {3, 0});
    CoreRangeSet core_range_set({core_range});
    CoreRangeSet core_range_set2 = core_range_set.merge(std::set<CoreRange>{core1});
    std::set<CoreRange> set_of_cores({CoreRange({2, 0}, {2, 0}), CoreRange({3, 0}, {3, 0}), CoreRange({5, 0}, {5, 0})});
    CoreRangeSet core_range_set3(set_of_cores);
    CoreRangeSet core_range_set4({CoreRange({5, 0}, {6, 0})});

    uint32_t sem2_id = tt_metal::CreateSemaphore(program_, core_range_set, 2);
    uint32_t sem3_id = tt_metal::CreateSemaphore(program_, core_range_set2, 3);
    uint32_t sem4_id = tt_metal::CreateSemaphore(program_, core_range_set2, 4);
    uint32_t sem5_id = tt_metal::CreateSemaphore(program_, core_range_set3, 5);
    uint32_t sem6_id = tt_metal::CreateSemaphore(program_, core_range_set4, 6);

    EXPECT_EQ(sem0_id, 0);
    EXPECT_EQ(sem1_id, 0);
    EXPECT_EQ(sem2_id, 0);
    EXPECT_EQ(sem3_id, 1);
    EXPECT_EQ(sem4_id, 2);
    EXPECT_EQ(sem5_id, 3);
    EXPECT_EQ(sem6_id, 0);
}

TEST_F(MeshDeviceFixture, TensixCreateSemaphoreOnMultipleRanges) {
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    tt_metal::Program program = tt_metal::CreateProgram(*this->devices_[0]);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);

    CoreCoord core_a(0, 0);
    CoreCoord core_b(2, 0);
    CoreCoord core_c(4, 0);

    CoreRangeSet ac_set(std::set<CoreRange>{CoreRange(core_a), CoreRange(core_c)});
    CoreRangeSet bc_set(std::set<CoreRange>{CoreRange(core_b), CoreRange(core_c)});
    CoreRangeSet ab_set(std::set<CoreRange>{CoreRange(core_a), CoreRange(core_b)});

    EXPECT_EQ(tt_metal::CreateSemaphore(program_, ac_set, 0), 0u);
    EXPECT_EQ(tt_metal::CreateSemaphore(program_, bc_set, 0), 1u);
    EXPECT_EQ(tt_metal::CreateSemaphore(program_, ab_set, 0), 2u);
}

}  // namespace tt::tt_metal
