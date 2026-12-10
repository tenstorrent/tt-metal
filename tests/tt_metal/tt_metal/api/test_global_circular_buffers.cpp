// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdint>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/cross_program/global_circular_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <exception>
#include <map>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "mesh_dispatch_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/data_formats/data_format.hpp>

// Access to internal API: ProgramImpl::finalize_offsets
#include "impl/program/program_impl.hpp"

namespace tt::tt_metal {

TEST_F(MeshDispatchFixture, TensixCreateGlobalCircularBuffers) {
    // No kernel is created here, but GlobalCircularBuffer itself is unsupported on Quasar: the tt-2xx firmware never
    // sets up remote CB interfaces, and Metal 2.0 programs cannot attach one (they reject legacy circular buffers).
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Skipped on Quasar: GlobalCircularBuffer is not supported on Quasar.";
    }
    CoreRangeSet cores(CoreRange({1, 1}, {1, 1}));
    CoreRangeSet cores2(CoreRange({1, 1}, {2, 2}));
    CoreRangeSet cores3(CoreRange({3, 3}, {3, 3}));
    auto mesh_device = devices_[0];

    {
        std::vector<std::pair<CoreCoord, CoreRangeSet>> sender_receiver_core_mapping = {{CoreCoord(0, 0), cores}};
        auto global_cb = tt::tt_metal::experimental::GlobalCircularBuffer(
            *mesh_device, sender_receiver_core_mapping, 3200, tt::tt_metal::BufferType::L1);
    }
    {
        std::vector<std::pair<CoreCoord, CoreRangeSet>> sender_receiver_core_mapping = {
            {CoreCoord(0, 0), cores}, {CoreCoord(1, 1), cores3}};
        // sender receiver cores overlap
        EXPECT_THROW(
            tt::tt_metal::experimental::GlobalCircularBuffer(
                *mesh_device, sender_receiver_core_mapping, 3200, tt::tt_metal::BufferType::L1),
            std::exception);
    }
    {
        std::vector<std::pair<CoreCoord, CoreRangeSet>> sender_receiver_core_mapping = {
            {CoreCoord(0, 0), cores}, {CoreCoord(0, 1), cores2}};
        // receiver cores overlap
        EXPECT_THROW(
            tt::tt_metal::experimental::GlobalCircularBuffer(
                *mesh_device, sender_receiver_core_mapping, 3200, tt::tt_metal::BufferType::L1),
            std::exception);
    }
}

// Runs in both fast and slow dispatch.
TEST_F(MeshDispatchFixture, TensixCreateGlobalCircularBufferWithExplicitQueue) {
    // No kernel is created here, but GlobalCircularBuffer itself is unsupported on Quasar: the tt-2xx firmware never
    // sets up remote CB interfaces, and Metal 2.0 programs cannot attach one (they reject legacy circular buffers).
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Skipped on Quasar: GlobalCircularBuffer is not supported on Quasar.";
    }
    CoreRangeSet receivers(CoreRange({1, 1}, {1, 1}));
    auto mesh_device = devices_[0];
    std::vector<std::pair<CoreCoord, CoreRangeSet>> sender_receiver_core_mapping = {{CoreCoord(0, 0), receivers}};
    auto global_cb = tt::tt_metal::experimental::GlobalCircularBuffer(
        mesh_device->mesh_command_queue(0), sender_receiver_core_mapping, 3200, tt::tt_metal::BufferType::L1);
    distributed::Synchronize(*mesh_device, std::nullopt);
}

// Runs in both fast and slow dispatch: a command queue id the device does not have is rejected in either mode.
TEST_F(MeshDispatchFixture, TensixGlobalCircularBufferRejectsOutOfRangeCqId) {
    // No kernel is created here, but GlobalCircularBuffer itself is unsupported on Quasar: the tt-2xx firmware never
    // sets up remote CB interfaces, and Metal 2.0 programs cannot attach one (they reject legacy circular buffers).
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Skipped on Quasar: GlobalCircularBuffer is not supported on Quasar.";
    }
    CoreRangeSet receivers(CoreRange({1, 1}, {1, 1}));
    auto mesh_device = devices_[0];
    std::vector<std::pair<CoreCoord, CoreRangeSet>> sender_receiver_core_mapping = {{CoreCoord(0, 0), receivers}};
    const uint8_t out_of_range_cq_id = mesh_device->num_hw_cqs();
    EXPECT_ANY_THROW(tt::tt_metal::experimental::GlobalCircularBuffer(
        *mesh_device, sender_receiver_core_mapping, 3200, tt::tt_metal::BufferType::L1, out_of_range_cq_id));
    EXPECT_ANY_THROW(tt::tt_metal::experimental::CreateGlobalCircularBuffer(
        *mesh_device, sender_receiver_core_mapping, 3200, tt::tt_metal::BufferType::L1, out_of_range_cq_id));
}

TEST_F(MeshDispatchFixture, TensixProgramGlobalCircularBuffersAPI) {
    // This test attaches a GlobalCircularBuffer to a program's (Gen 1) circular buffer config, and
    // GlobalCircularBuffer itself is unsupported on Quasar: the tt-2xx firmware never sets up remote CB interfaces,
    // and Metal 2.0 programs cannot attach one (a ProgramSpec has dataflow buffers and no circular buffers).
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Skipped on Quasar: GlobalCircularBuffer is not supported on Quasar.";
    }
    CoreCoord sender_core = CoreCoord(0, 0);
    CoreRangeSet sender_cores = CoreRangeSet(CoreRange(sender_core));
    CoreRangeSet receiver_cores(CoreRange({1, 1}, {2, 2}));
    CoreRangeSet dummy_receiver_cores(CoreRange({3, 3}, {3, 3}));
    uint32_t cb_page_size = 32;
    tt::DataFormat tile_format = tt::DataFormat::Float16_b;
    auto all_cores = sender_cores.merge(receiver_cores).merge(dummy_receiver_cores);

    auto mesh_device = devices_[0];

    std::vector<std::pair<CoreCoord, CoreRangeSet>> sender_receiver_core_mapping = {{sender_core, receiver_cores}};
    auto global_cb = tt::tt_metal::experimental::GlobalCircularBuffer(
        *mesh_device, sender_receiver_core_mapping, 3200, tt::tt_metal::BufferType::L1);
    std::vector<std::pair<CoreCoord, CoreRangeSet>> dummy_sender_receiver_core_mapping = {
        {CoreCoord(0, 0), dummy_receiver_cores}};
    auto dummy_global_cb = tt::tt_metal::experimental::GlobalCircularBuffer(
        *mesh_device, dummy_sender_receiver_core_mapping, 3200, tt::tt_metal::BufferType::L1);
    {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        tt_metal::Program program = CreateProgram(*mesh_device);

        tt::tt_metal::CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            all_cores,
            tt::tt_metal::DataMovementConfig{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default});
        uint32_t remote_cb_index = 31;
        uint32_t local_cb_index = 0;
        tt::tt_metal::CircularBufferConfig global_cb_config = tt::tt_metal::CircularBufferConfig(cb_page_size);
        global_cb_config.remote_index(remote_cb_index).set_page_size(cb_page_size).set_data_format(tile_format);
        global_cb_config.index(local_cb_index).set_page_size(cb_page_size).set_data_format(tile_format);
        EXPECT_THROW(global_cb_config.remote_index(2), std::exception);
        EXPECT_THROW(
            tt::tt_metal::experimental::CreateCircularBuffer(
                program, CoreRangeSet(CoreRange({3, 3})), global_cb_config, global_cb),
            std::exception);
        auto remote_cb =
            tt::tt_metal::experimental::CreateCircularBuffer(program, receiver_cores, global_cb_config, global_cb);
        program.impl().compile(mesh_device.get());
        program.impl().finalize_offsets(mesh_device.get());
        tt::tt_metal::experimental::UpdateDynamicCircularBufferAddress(program, remote_cb, global_cb);
        EXPECT_THROW(UpdateDynamicCircularBufferAddress(program, remote_cb, dummy_global_cb), std::exception);
    }
    {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        tt_metal::Program program = CreateProgram(*mesh_device);

        tt::tt_metal::CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            all_cores,
            tt::tt_metal::DataMovementConfig{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default});
        uint32_t remote_cb_index = 16;
        uint32_t local_cb_index = 17;
        tt::tt_metal::CircularBufferConfig global_cb_config = tt::tt_metal::CircularBufferConfig(cb_page_size);
        global_cb_config.remote_index(remote_cb_index).set_page_size(cb_page_size).set_data_format(tile_format);
        global_cb_config.index(local_cb_index).set_page_size(cb_page_size).set_data_format(tile_format);
        tt::tt_metal::experimental::CreateCircularBuffer(program, receiver_cores, global_cb_config, global_cb);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        EXPECT_THROW(program_.impl().finalize_offsets(mesh_device.get()), std::exception);
    }
}

}  // namespace tt::tt_metal
