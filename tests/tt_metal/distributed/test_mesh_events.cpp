// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdint>
#include <tt-metalium/execution/distributed.hpp>
#include <cstddef>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/mesh_event.hpp>
#include <tt_stl/span.hpp>
#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include <tt-metalium/data_formats/data_format.hpp>

namespace tt::tt_metal::distributed::test {
namespace {

using MeshEventsTestSuite = GenericMultiCQMeshDeviceFixture;

TEST_F(MeshEventsTestSuite, ReplicatedAsyncIO) {
    uint32_t NUM_TILES = 1000;
    uint32_t num_iterations = 20;
    int32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::L1, .bottom_up = false};
    ReplicatedBufferConfig global_buffer_config = {
        .size = NUM_TILES * single_tile_size,
    };

    std::shared_ptr<MeshBuffer> buf =
        MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    for (std::size_t i = 0; i < num_iterations; i++) {
        std::vector<uint32_t> src_vec(NUM_TILES * single_tile_size / sizeof(uint32_t), 0);
        std::iota(src_vec.begin(), src_vec.end(), i);

        std::vector<std::vector<uint32_t>> readback_vecs = {};
        // Writes on CQ 0
        EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), buf, src_vec);
        // Device to Device Synchronization
        auto write_event = mesh_device_->mesh_command_queue(0).enqueue_record_event();
        mesh_device_->mesh_command_queue(1).enqueue_wait_for_event(write_event);

        // Reads on CQ 1
        for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
            readback_vecs.push_back({});
            ReadShard(mesh_device_->mesh_command_queue(1), readback_vecs.back(), buf, coord);
        }

        for (auto& vec : readback_vecs) {
            EXPECT_EQ(vec, src_vec);
        }
    }
}

TEST_F(MeshEventsTestSuite, CustomDeviceRanges) {
    if (mesh_device_->num_devices() == 1) {
        GTEST_SKIP() << "Skipping test for a unit-size mesh device";
    }
    uint32_t NUM_TILES = 1000;
    uint32_t num_iterations = 20;
    int32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::L1, .bottom_up = false};
    ReplicatedBufferConfig global_buffer_config = {
        .size = NUM_TILES * single_tile_size,
    };

    std::shared_ptr<MeshBuffer> buf =
        MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    for (std::size_t i = 0; i < num_iterations; i++) {
        std::vector<uint32_t> src_vec(NUM_TILES * single_tile_size / sizeof(uint32_t), i);
        std::iota(src_vec.begin(), src_vec.end(), i);
        MeshCoordinateRange devices_0(MeshCoordinate{0, 0}, MeshCoordinate{0, mesh_device_->num_cols() - 1});
        MeshCoordinateRange devices_1(MeshCoordinate{1, 0}, MeshCoordinate{1, mesh_device_->num_cols() - 1});

        std::vector<std::vector<uint32_t>> readback_vecs = {};

        mesh_device_->mesh_command_queue(1).enqueue_write_shard_to_sub_grid(*buf, src_vec.data(), devices_0, false);
        auto event0 = mesh_device_->mesh_command_queue(1).enqueue_record_event({}, devices_0);
        mesh_device_->mesh_command_queue(0).enqueue_wait_for_event(event0);

        for (const auto& coord : devices_0) {
            readback_vecs.push_back({});
            ReadShard(mesh_device_->mesh_command_queue(0), readback_vecs.back(), buf, coord);
        }

        mesh_device_->mesh_command_queue(1).enqueue_write_shard_to_sub_grid(*buf, src_vec.data(), devices_1, false);
        auto event1 = mesh_device_->mesh_command_queue(1).enqueue_record_event_to_host({}, devices_1);
        EventSynchronize(event1);

        for (const auto& coord : devices_1) {
            readback_vecs.push_back({});
            ReadShard(mesh_device_->mesh_command_queue(0), readback_vecs.back(), buf, coord);
        }
        for (auto& vec : readback_vecs) {
            EXPECT_EQ(vec, src_vec);
        }
    }
    Finish(mesh_device_->mesh_command_queue(0));
    Finish(mesh_device_->mesh_command_queue(1));
}

TEST_F(MeshEventsTestSuite, MultiCQNonBlockingReads) {
    // Reads and writes on 2 CQs
    auto& write_cq = mesh_device_->mesh_command_queue(0);
    auto& read_cq = mesh_device_->mesh_command_queue(1);

    uint32_t num_tiles = 1024;
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);
    uint32_t dram_buffer_size = single_tile_size * num_tiles;

    constexpr uint32_t NUM_ITERS = 500;

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = dram_buffer_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = true};
    ReplicatedBufferConfig global_buffer_config{.size = dram_buffer_size};
    MeshCoordinateRange devices_0(mesh_device_->shape());

    uint32_t num_devices = mesh_device_->num_devices();

    // Read and write different data from the same buffer across iterations
    auto buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());
    // Initialize containers to store input and output data
    std::vector<std::vector<uint32_t>> input_shard_data = {};
    std::vector<std::vector<distributed::ShardDataTransfer>> read_shards = {};
    std::vector<std::vector<uint32_t>> output_shard_data = {};

    for (int i = 0; i < NUM_ITERS; i++) {
        // Initialize different input data across iterations
        input_shard_data.push_back(std::vector<uint32_t>(dram_buffer_size / sizeof(uint32_t)));
        std::iota(input_shard_data.back().begin(), input_shard_data.back().end(), i);
        // Initialize ShardDataTransfer objects for reads across iterations and allocate
        // output buffers on host
        read_shards.push_back({});
        for (const auto& device_coord : devices_0) {
            output_shard_data.push_back(std::vector<uint32_t>(input_shard_data.back().size()));
            read_shards.back().push_back(
                distributed::ShardDataTransfer{device_coord}.host_data(output_shard_data.back().data()));
        }
    }

    // Events signalling read and write completion
    std::vector<MeshEvent> write_events;
    std::vector<MeshEvent> read_events;

    for (int i = 0; i < NUM_ITERS; i++) {
        if (i > 0) {
            // Wait for read to complete before writing, since the same
            // buffer is used across iterations
            write_cq.enqueue_wait_for_event(read_events.back());
        }
        EnqueueWriteMeshBuffer(write_cq, buffer, input_shard_data[i], true);
        write_events.push_back(write_cq.enqueue_record_event_to_host());
        // Wait for write to complete before reading
        read_cq.enqueue_wait_for_event(write_events.back());
        read_cq.enqueue_read_shards(read_shards[i], buffer, false);
        read_events.push_back(read_cq.enqueue_record_event_to_host());
    }

    // Stall on read and write CQs before data verification
    Finish(write_cq);
    Finish(read_cq);

    uint32_t idx = 0;
    for (auto& dst_vec : output_shard_data) {
        EXPECT_EQ(dst_vec, input_shard_data[idx / num_devices]);
        idx++;
    }
}

TEST_F(MeshEventsTestSuite, EventQuery) {
    uint32_t NUM_ITERS = 500;
    // Stress EventQuery API and ensure that an event is marked as completed post synchronization.
    for (auto i = 0; i < NUM_ITERS; i++) {
        auto event = mesh_device_->mesh_command_queue(0).enqueue_record_event_to_host();
        if (i % 10 == 0) {
            EventSynchronize(event);
            EXPECT_TRUE(EventQuery(event));
        }
    }
    // Create a dummy event from the future that has not been issued yet.
    auto event = MeshEvent(0xffff, mesh_device_->mesh_command_queue(0), MeshCoordinateRange(mesh_device_->shape()));
    EXPECT_FALSE(EventQuery(event));  // Querying an event that has not been issued should return false.
}

}  // namespace
}  // namespace tt::tt_metal::distributed::test
