// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <fmt/base.h>
#include <enchantum/enchantum.hpp>
#include <cstdlib>
#include <sys/types.h>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include "allocator/allocator.hpp"
#include "dispatch/system_memory_manager.hpp"
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "impl/dispatch/command_queue_common.hpp"
#include "command_queue_fixture.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include "dispatch_test_utils.hpp"
#include "impl/dispatch/dispatch_settings.hpp"
#include "impl/dispatch/slow_dispatch.hpp"
#include "gtest/gtest.h"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/utils/math.hpp>
#include "multi_command_queue_fixture.hpp"
#include <tt-metalium/vocabulary/shape2d.hpp>
#include "impl/context/metal_context.hpp"
#include <tt-umd/types/arch.hpp>

#include <tt-umd/types/core_coordinates.hpp>
#include <impl/dispatch/dispatch_mem_map.hpp>
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal {

using std::vector;

struct BufferStressTestConfig {
    // Used for normal write/read tests
    uint32_t seed;
    uint32_t num_pages_total;

    uint32_t page_size;
    uint32_t max_num_pages_per_buffer;

    // Used for wrap test
    uint32_t num_iterations;
    uint32_t num_issue_queue_wraps;  // stop early once the writes fill the issue queue this many times
    uint32_t num_unique_vectors;
};

class BufferStressTestConfigSharded {
public:
    uint32_t seed{};
    uint32_t num_iterations = 100;

    const std::array<uint32_t, 2> max_num_pages_per_core;
    const std::array<uint32_t, 2> max_num_cores;

    std::array<uint32_t, 2> num_pages_per_core{};
    std::array<uint32_t, 2> num_cores{};
    std::array<uint32_t, 2> page_shape = {32, 32};
    uint32_t element_size = 1;
    TensorMemoryLayout mem_config = TensorMemoryLayout::HEIGHT_SHARDED;
    ShardOrientation shard_orientation = ShardOrientation::ROW_MAJOR;

    BufferStressTestConfigSharded(std::array<uint32_t, 2> pages_per_core, std::array<uint32_t, 2> cores) :
        max_num_pages_per_core(pages_per_core),
        max_num_cores(cores),
        num_pages_per_core(pages_per_core),
        num_cores(cores) {}

    std::array<uint32_t, 2> tensor2d_shape_in_pages() {
        return {num_pages_per_core[0] * num_cores[0], num_pages_per_core[1] * num_cores[1]};
    }

    uint32_t num_pages() { return tensor2d_shape_in_pages()[0] * tensor2d_shape_in_pages()[1]; }

    std::array<uint32_t, 2> shard_shape() {
        return {num_pages_per_core[0] * page_shape[0], num_pages_per_core[1] * page_shape[1]};
    }

    CoreRangeSet shard_grid() {
        return CoreRangeSet(std::set<CoreRange>(
            {CoreRange(CoreCoord(0, 0), CoreCoord(this->num_cores[0] - 1, this->num_cores[1] - 1))}));
    }

    ShardSpecBuffer shard_parameters() {
        return ShardSpecBuffer(
            this->shard_grid(),
            this->shard_shape(),
            this->shard_orientation,
            this->page_shape,
            this->tensor2d_shape_in_pages());
    }

    uint32_t page_size() { return page_shape[0] * page_shape[1] * element_size; }
};

struct ShardedSubBufferStressTestConfig {
    uint32_t buffer_size = 0;
    uint32_t page_size = 0;
    uint32_t region_offset = 0;
    uint32_t region_size = 0;
    CoreRangeSet cores;
    Shape2D shard_shape;
    Shape2D page_shape;
    Shape2D tensor2d_shape_in_pages;
    TensorMemoryLayout layout;
    ShardOrientation orientation;
};

namespace local_test_functions {

vector<uint32_t> generate_arange_vector(uint32_t size_bytes) {
    TT_FATAL(size_bytes % sizeof(uint32_t) == 0, "Error");
    vector<uint32_t> src(size_bytes / sizeof(uint32_t), 0);

    for (uint32_t i = 0; i < src.size(); i++) {
        src.at(i) = i;
    }
    return src;
}

void clear_buffer(distributed::MeshCommandQueue& cq, const std::shared_ptr<distributed::MeshBuffer>& buffer) {
    TT_FATAL(buffer->size() % sizeof(uint32_t) == 0, "Error");
    vector<uint32_t> zeroes(buffer->size() / sizeof(uint32_t), 0);
    distributed::WriteShard(cq, buffer, zeroes, distributed::MeshCoordinate(0, 0));
}

// Pages of page_size that fit in the largest free block of one bank of buffer_type.
uint32_t max_pages_per_bank(const distributed::MeshDevice& mesh_device, BufferType buffer_type, uint32_t page_size) {
    const std::unique_ptr<Allocator>& allocator = mesh_device.allocator();
    const DeviceAddr aligned_page_size = tt::align(page_size, allocator->get_alignment(buffer_type));
    return static_cast<uint32_t>(allocator->get_statistics(buffer_type).largest_free_block_bytes / aligned_page_size);
}

// Pages of page_size that fit in an interleaved buffer of buffer_type.
uint32_t max_interleaved_pages(const distributed::MeshDevice& mesh_device, BufferType buffer_type, uint32_t page_size) {
    return max_pages_per_bank(mesh_device, buffer_type, page_size) *
           mesh_device.allocator()->get_num_banks(buffer_type);
}

// Sharding args with tile-sized shards over cores (0,0)..end_core. When end_core lies outside grid_size, the cores are
// clamped to the grid and the shards grow so the fewer shards still cover every page of the tensor: the legacy shard
// spec places one shard per core and leaves pages beyond the last shard unmapped.
BufferShardingArgs sharding_args_within_grid(
    const CoreCoord& end_core,
    const CoreCoord& grid_size,
    ShardOrientation orientation,
    const std::array<uint32_t, 2>& page_shape,
    const std::array<uint32_t, 2>& tensor2d_shape_in_pages,
    TensorMemoryLayout layout) {
    const std::array<uint32_t, 2> tile_shape = {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};
    if (end_core.x < grid_size.x && end_core.y < grid_size.y) {
        return BufferShardingArgs(
            ShardSpecBuffer(
                CoreRangeSet(CoreRange(CoreCoord(0, 0), end_core)),
                tile_shape,
                orientation,
                page_shape,
                tensor2d_shape_in_pages),
            layout);
    }
    const CoreRange cores(
        CoreCoord(0, 0), CoreCoord(std::min(end_core.x, grid_size.x - 1), std::min(end_core.y, grid_size.y - 1)));
    const uint32_t num_cores = cores.size();
    const uint32_t tensor_height_in_pages = tensor2d_shape_in_pages[0];
    const uint32_t tensor_width_in_pages = tensor2d_shape_in_pages[1];
    const uint32_t tile_width_in_pages = tile_shape[1] / page_shape[1];
    std::array<uint32_t, 2> shard_shape_in_pages{};
    if (layout == TensorMemoryLayout::HEIGHT_SHARDED) {
        shard_shape_in_pages = {
            tt::div_up(tt::div_up(tensor_height_in_pages * tensor_width_in_pages, num_cores), tile_width_in_pages),
            tile_width_in_pages};
    } else {
        const uint32_t num_shard_columns = tt::div_up(tensor_width_in_pages, tile_width_in_pages);
        if (num_shard_columns <= num_cores) {
            shard_shape_in_pages = {
                tt::div_up(tensor_height_in_pages, num_cores / num_shard_columns), tile_width_in_pages};
        } else {
            shard_shape_in_pages = {tensor_height_in_pages, tt::div_up(tensor_width_in_pages, num_cores)};
        }
    }
    return BufferShardingArgs(
        ShardSpecBuffer(
            CoreRangeSet(cores),
            {shard_shape_in_pages[0] * page_shape[0], shard_shape_in_pages[1] * page_shape[1]},
            orientation,
            page_shape,
            tensor2d_shape_in_pages),
        layout);
}

vector<ShardedSubBufferStressTestConfig> generate_sharded_sub_buffer_test_configs(uint32_t max_buffer_size) {
    vector<ShardedSubBufferStressTestConfig> configs;

    uint32_t buffer_size = 0;
    while (buffer_size <= max_buffer_size) {
        uint32_t page_size = 4;
        while (page_size <= buffer_size) {
            uint32_t region_offset = 0;
            while (buffer_size % page_size == 0 && region_offset < buffer_size) {
                uint32_t region_size = page_size;
                while (region_offset + region_size <= buffer_size) {
                    CoreCoord start(0, 0);
                    for (uint32_t end_core_idx = 3; end_core_idx <= 4; end_core_idx++) {
                        CoreCoord end(end_core_idx, end_core_idx);
                        CoreRange cores(start, end);
                        const uint32_t num_pages = buffer_size / page_size;
                        const uint32_t num_shards = cores.size();
                        const uint32_t num_pages_per_shard = tt::div_up(num_pages, num_shards);
                        uint32_t page_shape_height_div_factor = 1;
                        while (page_shape_height_div_factor <= num_pages_per_shard) {
                            uint32_t page_shape_width_div_factor = 1;
                            while (page_shape_width_div_factor <= num_pages_per_shard) {
                                if (page_shape_width_div_factor * page_shape_height_div_factor == num_pages_per_shard) {
                                    uint32_t tensor2d_shape_in_pages_height = page_shape_height_div_factor;
                                    while (tensor2d_shape_in_pages_height <= num_pages) {
                                        uint32_t tensor2d_shape_in_pages_width = page_shape_width_div_factor;
                                        while (tensor2d_shape_in_pages_width <= num_pages) {
                                            if (tensor2d_shape_in_pages_height * tensor2d_shape_in_pages_width ==
                                                num_pages) {
                                                for (TensorMemoryLayout layout :
                                                     {TensorMemoryLayout::HEIGHT_SHARDED,
                                                      TensorMemoryLayout::BLOCK_SHARDED,
                                                      TensorMemoryLayout::WIDTH_SHARDED}) {
                                                    for (ShardOrientation orientation :
                                                         {ShardOrientation::COL_MAJOR, ShardOrientation::ROW_MAJOR}) {
                                                        ShardedSubBufferStressTestConfig config{
                                                            .buffer_size = buffer_size,
                                                            .page_size = page_size,
                                                            .region_offset = region_offset,
                                                            .region_size = region_size,
                                                            .cores = CoreRangeSet(cores),
                                                            .shard_shape =
                                                                {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
                                                            .page_shape =
                                                                {tt::constants::TILE_HEIGHT /
                                                                     page_shape_height_div_factor,
                                                                 tt::constants::TILE_WIDTH /
                                                                     page_shape_width_div_factor},
                                                            .tensor2d_shape_in_pages =
                                                                {tensor2d_shape_in_pages_height,
                                                                 tensor2d_shape_in_pages_width},
                                                            .layout = layout,
                                                            .orientation = orientation};
                                                        configs.push_back(config);
                                                    }
                                                }
                                            }
                                            tensor2d_shape_in_pages_width += page_shape_width_div_factor;
                                        }
                                        tensor2d_shape_in_pages_height += page_shape_height_div_factor;
                                    }
                                }
                                page_shape_width_div_factor += 1;
                            }
                            page_shape_height_div_factor += 1;
                        }
                    }
                    region_size += 2 * page_size;
                }
                region_offset += page_size;
            }
            page_size += sizeof(uint32_t);
        }
        buffer_size += 2 * sizeof(uint32_t);
    }

    return configs;
}

// These are helper functions that are used for Slow Dispatch based IO. These are used in tests mixing Fast Dispatch IO
// with Slow Dispatch for validation.
std::shared_ptr<distributed::MeshBuffer> CreateSlowDispatchMeshBufferView(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const TestBufferConfig& config,
    const std::shared_ptr<distributed::MeshBuffer>& buf,
    const std::optional<BufferShardingArgs>& sharding_args) {
    distributed::DeviceLocalBufferConfig local_config{
        .page_size = config.page_size, .buffer_type = config.buftype, .bottom_up = false};
    if (sharding_args.has_value()) {
        local_config.sharding_args = sharding_args.value();
    }
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = buf->size()}, local_config, mesh_device.get(), buf->address());
}

// These are helper functions used to write and read from a region of a MeshBuffer (sub-buffer)
void EnqueueWriteMeshSubBuffer(
    distributed::MeshCommandQueue& cq,
    const std::shared_ptr<distributed::MeshBuffer>& buffer,
    const std::vector<uint32_t>& src,
    const BufferRegion& region,
    bool blocking) {
    auto shard_data_transfer = distributed::ShardDataTransfer{distributed::MeshCoordinate(0, 0)}
                                   .host_data(static_cast<void*>(const_cast<uint32_t*>(src.data())))
                                   .region(region);

    cq.enqueue_write_shards(buffer, {shard_data_transfer}, blocking);
}

void EnqueueReadMeshSubBuffer(
    distributed::MeshCommandQueue& cq,
    std::vector<uint32_t>& dst,
    const std::shared_ptr<distributed::MeshBuffer>& buffer,
    const BufferRegion& region,
    bool blocking) {
    auto shard_data_transfer =
        distributed::ShardDataTransfer{distributed::MeshCoordinate(0, 0)}.host_data(dst.data()).region(region);

    cq.enqueue_read_shards({shard_data_transfer}, buffer, blocking);
}

template <bool cq_dispatch_only = false>
void test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshCommandQueue& cq,
    const TestBufferConfig& config) {
    auto* device = mesh_device->impl().get_devices()[0];
    // Clear out command queue
    uint16_t channel =
        tt::tt_metal::MetalContext::instance().get_cluster().get_assigned_channel_for_device(device->id());
    const CqBacking& backing = device->sysmem_manager().backing();
    uint32_t cq_size = backing.cq_size();
    uint32_t cq_start =
        MetalContext::instance().dispatch_mem_map().get_host_command_queue_addr(CommandQueueHostAddrType::UNRESERVED);
    auto device_coord = distributed::MeshCoordinate(0, 0);
    std::vector<uint32_t> cq_zeros((cq_size - cq_start) / sizeof(uint32_t), 0);
    // Work queued earlier (e.g. at device open) may not have been fetched yet; zeroing would erase its commands.
    distributed::Finish(cq);
    backing.write_cq_memory(
        device->id(), channel, cq_zeros.data(), cq_size - cq_start, backing.cq_base_addr(0, channel) + cq_start);

    for (const bool cq_write : {true, false}) {
        for (const bool cq_read : {true, false}) {
            if constexpr (cq_dispatch_only) {
                if (not(cq_write and cq_read)) {
                    continue;
                }
            }
            if (not cq_write and not cq_read) {
                continue;
            }
            size_t buf_size = config.num_pages * config.page_size;

            std::shared_ptr<distributed::MeshBuffer> bufa;

            const distributed::ReplicatedBufferConfig buffer_config{.size = buf_size};

            if (config.sharding_args.has_value()) {
                distributed::DeviceLocalBufferConfig local_config{
                    .page_size = config.page_size,
                    .buffer_type = config.buftype,
                    .sharding_args = config.sharding_args.value(),
                    .bottom_up = false};
                bufa = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
            } else {
                distributed::DeviceLocalBufferConfig local_config{
                    .page_size = config.page_size,
                    .buffer_type = config.buftype,
                    .bottom_up = false,
                };
                bufa = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
            }

            vector<uint32_t> src = generate_arange_vector(bufa->size());

            if (cq_write) {
                distributed::WriteShard(cq, bufa, src, device_coord);
            } else {
                auto slow_dispatch_buffer =
                    CreateSlowDispatchMeshBufferView(mesh_device, config, bufa, config.sharding_args);
                slow_dispatch::WriteToBuffer(*slow_dispatch_buffer, src);
                if (config.buftype == BufferType::DRAM) {
                    tt::tt_metal::MetalContext::instance().get_cluster().dram_barrier(device->id());
                } else {
                    tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(device->id());
                }
            }

            vector<uint32_t> result;
            result.resize(buf_size / sizeof(uint32_t));

            if (cq_write and not cq_read) {
                distributed::Finish(cq);
            }

            if (cq_read) {
                distributed::ReadShard(cq, result, bufa, device_coord);
            } else {
                auto slow_dispatch_buffer =
                    CreateSlowDispatchMeshBufferView(mesh_device, config, bufa, config.sharding_args);
                slow_dispatch::ReadFromBuffer(*slow_dispatch_buffer, result);
            }

            EXPECT_EQ(src, result);
        }
    }
}

template <bool blocking>
bool stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshCommandQueue& cq,
    const BufferStressTestConfig& config) {
    srand(config.seed);
    bool pass = true;
    uint32_t num_pages_left = config.num_pages_total;

    std::vector<std::shared_ptr<distributed::MeshBuffer>> buffers;
    std::vector<std::vector<uint32_t>> srcs;
    std::vector<std::vector<uint32_t>> dsts;
    while (num_pages_left) {
        uint32_t num_pages = std::min((rand() % (config.max_num_pages_per_buffer)) + 1, num_pages_left);
        num_pages_left -= num_pages;

        uint32_t buf_size = num_pages * config.page_size;
        vector<uint32_t> src(buf_size / sizeof(uint32_t), 0);

        for (unsigned int& val : src) {
            val = rand();
        }

        BufferType buftype = BufferType::DRAM;
        if ((rand() % 2) == 0) {
            buftype = BufferType::L1;
        }

        distributed::DeviceLocalBufferConfig local_config{
            .page_size = config.page_size, .buffer_type = buftype, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config {
            .size = buf_size
        };

        std::shared_ptr<distributed::MeshBuffer> buf;
        try {
            buf = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
        } catch (...) {
            Finish(cq);
            size_t i = 0;
            for (const auto& dst : dsts) {
                EXPECT_EQ(srcs[i++], dst);
            }
            srcs.clear();
            dsts.clear();
            buffers.clear();
            buf = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
        }
        auto coord = distributed::MeshCoordinate(0, 0);
        distributed::WriteShard(cq, buf, src, coord);
        vector<uint32_t> dst;
        if constexpr (blocking) {
            distributed::ReadShard(cq, dst, buf, coord);
            EXPECT_EQ(src, dst);
        } else {
            srcs.push_back(std::move(src));
            dsts.push_back(dst);
            buffers.push_back(std::move(buf));  // Ensures that buffer not destroyed when moved out of scope
            distributed::ReadShard(cq, dsts[dsts.size() - 1], buffers[buffers.size() - 1], coord);
        }
    }

    if constexpr (not blocking) {
        Finish(cq);
        size_t i = 0;
        for (const auto& dst : dsts) {
            EXPECT_EQ(srcs[i++], dst);
        }
    }
    return pass;
}

void stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer_sharded(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshCommandQueue& cq,
    BufferStressTestConfigSharded& config,
    BufferType buftype,
    bool read_only) {
    srand(config.seed);

    auto device_coord = distributed::MeshCoordinate(0, 0);

    for (const bool cq_write : {true, false}) {
        for (const bool cq_read : {true, false}) {
            // Temp until >64k writes enabled
            if (read_only and cq_write) {
                continue;
            }
            if (not cq_write and not cq_read) {
                continue;
            }
            // first keep num_pages_per_core consistent and increase num_cores
            for (uint32_t iteration_id = 0; iteration_id < config.num_iterations; iteration_id++) {
                auto shard_spec = config.shard_parameters();

                // explore a tensor_shape , keeping inner pages constant
                uint32_t num_pages = config.num_pages();

                uint32_t buf_size = num_pages * config.page_size();
                vector<uint32_t> src(buf_size / sizeof(uint32_t), 0);

                for (uint32_t i = 0; i < src.size(); i++) {
                    src.at(i) = i;
                }

                distributed::DeviceLocalBufferConfig local_config{
                    .page_size = config.page_size(), .buffer_type = buftype, .bottom_up = false};
                const distributed::ReplicatedBufferConfig buffer_config{.size = buf_size};
                auto buf = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());

                TestBufferConfig test_config = {
                    .num_pages = buf_size / config.page_size(), .page_size = config.page_size(), .buftype = buftype};

                vector<uint32_t> src2 = src;
                if (cq_write) {
                    distributed::WriteShard(cq, buf, src, device_coord, false);
                } else {
                    auto slow_dispatch_buffer =
                        CreateSlowDispatchMeshBufferView(mesh_device, test_config, buf, std::nullopt);
                    slow_dispatch::WriteToBuffer(*slow_dispatch_buffer, src);
                    const auto device_id = mesh_device->get_device_ids()[0];
                    if (buftype == BufferType::DRAM) {
                        tt::tt_metal::MetalContext::instance().get_cluster().dram_barrier(device_id);
                    } else {
                        tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(device_id);
                    }
                }

                if (cq_write and not cq_read) {
                    Finish(cq);
                }

                vector<uint32_t> res;
                res.resize(buf_size / sizeof(uint32_t));
                if (cq_read) {
                    distributed::ReadShard(cq, res, buf, device_coord, true);
                } else {
                    auto slow_dispatch_buffer =
                        CreateSlowDispatchMeshBufferView(mesh_device, test_config, buf, std::nullopt);
                    slow_dispatch::ReadFromBuffer(*slow_dispatch_buffer, res);
                }
                EXPECT_EQ(src, res);
            }
        }
    }
}

std::pair<std::shared_ptr<distributed::MeshBuffer>, std::vector<uint32_t>> EnqueueWriteShard_prior_to_wrap(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshCommandQueue& cq,
    const TestBufferConfig& config) {
    size_t buf_size = config.num_pages * config.page_size;

    distributed::DeviceLocalBufferConfig local_config{
        .page_size = config.page_size, .buffer_type = config.buftype, .bottom_up = false};

    const distributed::ReplicatedBufferConfig buffer_config{.size = buf_size};

    auto buffer = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());

    std::vector<uint32_t> src =
        create_random_vector_of_bfloat16(buf_size, 100, std::chrono::system_clock::now().time_since_epoch().count());

    distributed::WriteShard(cq, buffer, src, distributed::MeshCoordinate(0, 0), false);
    return std::make_pair(std::move(buffer), src);
}

void test_EnqueueWrap_on_EnqueueReadBuffer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshCommandQueue& cq,
    const TestBufferConfig& config) {
    auto [buffer, src] = EnqueueWriteShard_prior_to_wrap(mesh_device, cq, config);
    vector<uint32_t> dst;
    distributed::ReadShard(cq, dst, buffer, distributed::MeshCoordinate(0, 0), true);

    EXPECT_EQ(src, dst);
}

bool stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer_wrap(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshCommandQueue& cq,
    const BufferStressTestConfig& config) {
    srand(config.seed);

    vector<vector<uint32_t>> unique_vectors;
    for (uint32_t i = 0; i < config.num_unique_vectors; i++) {
        uint32_t num_pages = (rand() % (config.max_num_pages_per_buffer)) + 1;
        size_t buf_size = num_pages * config.page_size;
        unique_vectors.push_back(create_random_vector_of_bfloat16(
            buf_size, 100, std::chrono::system_clock::now().time_since_epoch().count()));
    }

    vector<std::shared_ptr<distributed::MeshBuffer>> bufs;
    uint32_t start = 0;
    const uint32_t issue_queue_size =
        mesh_device->impl().get_devices()[0]->sysmem_manager().get_issue_queue_size(static_cast<uint8_t>(cq.id()));
    const uint64_t bytes_to_wrap = uint64_t{config.num_issue_queue_wraps} * issue_queue_size;
    uint64_t bytes_written = 0;
    uint32_t num_writes = 0;

    for (uint32_t i = 0; i < config.num_iterations && bytes_written < bytes_to_wrap; i++) {
        size_t buf_size = unique_vectors[i % unique_vectors.size()].size() * sizeof(uint32_t);
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = config.page_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buf_size};
        try {
            bufs.push_back(distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get()));
        } catch (const std::exception& e) {
            log_info(tt::LogTest, "Deallocating on iteration {}", i);
            bufs.clear();
            start = i;
            bufs = {distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get())};
        }
        distributed::WriteShard(
            cq,
            bufs[bufs.size() - 1],
            unique_vectors[i % unique_vectors.size()],
            distributed::MeshCoordinate(0, 0),
            false);
        bytes_written += buf_size;
        num_writes++;
    }
    log_info(
        tt::LogTest,
        "Wrote {} B in {} writes, {:.1f}x the {} B issue queue",
        bytes_written,
        num_writes,
        static_cast<double>(bytes_written) / issue_queue_size,
        issue_queue_size);

    log_info(tt::LogTest, "Comparing {} buffers", bufs.size());
    bool pass = true;
    vector<uint32_t> dst;
    uint32_t idx = start;
    for (const auto& buffer : bufs) {
        distributed::ReadShard(cq, dst, buffer, distributed::MeshCoordinate(0, 0), true);
        pass &= dst == unique_vectors[idx % unique_vectors.size()];
        idx++;
    }

    return pass;
}

bool test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    vector<std::reference_wrapper<distributed::MeshCommandQueue>>& cqs,
    const TestBufferConfig& config) {
    bool pass = true;
    for (const bool use_void_star_api : {true, false}) {
        size_t buf_size = config.num_pages * config.page_size;
        std::vector<std::shared_ptr<distributed::MeshBuffer>> buffers;
        std::vector<std::vector<uint32_t>> srcs;
        for (uint i = 0; i < cqs.size(); i++) {
            distributed::DeviceLocalBufferConfig dram_config{
                .page_size = config.page_size,
                .buffer_type = config.buftype,
                .bottom_up = false};
            const distributed::ReplicatedBufferConfig buffer_config{
                .size = buf_size};

            buffers.push_back(distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get()));
            srcs.push_back(generate_arange_vector(buffers[i]->size()));
            distributed::WriteShard(cqs[i], buffers[i], srcs[i], distributed::MeshCoordinate(0, 0), false);
        }

        for (uint i = 0; i < cqs.size(); i++) {
            std::vector<uint32_t> result;
            if (use_void_star_api) {
                result.resize(buf_size / sizeof(uint32_t));
                distributed::ReadShard(cqs[i], result, buffers[i], distributed::MeshCoordinate(0, 0), true);
            } else {
                distributed::ReadShard(cqs[i], result, buffers[i], distributed::MeshCoordinate(0, 0), true);
            }
            bool local_pass = (srcs[i] == result);
            pass &= local_pass;
        }
    }

    return pass;
}

bool test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue_sub_buffer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    vector<std::reference_wrapper<distributed::MeshCommandQueue>>& cqs,
    uint32_t page_size,
    uint32_t buffer_num_pages,
    const std::array<uint32_t, 3>& region_start_pages,
    uint32_t region_num_pages,
    BufferType buffer_type) {
    bool pass = true;
    const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_num_pages * page_size};

    for (const uint32_t region_start_page : region_start_pages) {
        const BufferRegion region(region_start_page * page_size, region_num_pages * page_size);
        for (auto cq : cqs) {
            distributed::DeviceLocalBufferConfig local_config{
                .page_size = page_size, .buffer_type = buffer_type, .bottom_up = false};
            auto buffer = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());

            clear_buffer(cq, buffer);
            auto src = generate_arange_vector(region.size);
            EnqueueWriteMeshSubBuffer(cq, buffer, src, region, false);

            vector<uint32_t> result(region.size / sizeof(uint32_t));
            EnqueueReadMeshSubBuffer(cq, result, buffer, region, true);
            pass &= (src == result);
        }
    }

    return pass;
}

bool test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue_single_sub_buffer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    vector<std::reference_wrapper<distributed::MeshCommandQueue>>& cqs,
    uint32_t page_size,
    uint32_t buffer_num_pages,
    uint32_t region_start_page,
    uint32_t region_num_pages,
    BufferType buffer_type) {
    bool pass = true;
    const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_num_pages * page_size};
    const BufferRegion region(region_start_page * page_size, region_num_pages * page_size);

    for (auto cq : cqs) {
        distributed::DeviceLocalBufferConfig local_config{
            .page_size = page_size, .buffer_type = buffer_type, .bottom_up = false};
        auto buffer = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());

        clear_buffer(cq, buffer);
        auto src = generate_arange_vector(region.size);
        EnqueueWriteMeshSubBuffer(cq, buffer, src, region, false);

        vector<uint32_t> result(region.size / sizeof(uint32_t));
        EnqueueReadMeshSubBuffer(cq, result, buffer, region, true);
        pass &= (src == result);
    }

    return pass;
}

}  // end namespace local_test_functions

namespace basic_tests {
namespace dram_tests {

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, WriteOneTileToDramBank0) {
    TestBufferConfig config = {.num_pages = 1, .page_size = 2048, .buftype = BufferType::DRAM};
    for (const auto& mesh_device : devices_) {
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, WriteOneTileToAllDramBanks) {
    for (const auto& mesh_device : devices_) {
        TestBufferConfig config = {
            .num_pages = uint32_t(mesh_device->allocator()->get_num_banks(BufferType::DRAM)),
            .page_size = 2048,
            .buftype = BufferType::DRAM};

        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, WriteOneTileAcrossAllDramBanksTwiceRoundRobin) {
    constexpr uint32_t num_round_robins = 2;
    for (const auto& mesh_device : devices_) {
        TestBufferConfig config = {
            .num_pages = num_round_robins * (mesh_device->allocator()->get_num_banks(BufferType::DRAM)),
            .page_size = 2048,
            .buftype = BufferType::DRAM};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, Sending131072Pages) {
    for (const auto& mesh_device : devices_) {
        TestBufferConfig config = {.num_pages = 131072, .page_size = 128, .buftype = BufferType::DRAM};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

// Covers the band of page sizes that take more than one NoC burst each but still stream through the prefetcher's
// scratch buffer, between the single-burst read path and the one for pages too large to buffer. The other page sizes
// here all fit in one burst. 32 KB clears Blackhole's 16 KB NOC_MAX_BURST_SIZE while staying under the worker
// prefetcher's scratch buffer and the max prefetch command size. It does not clear Quasar's 64 KB burst, and it
// exceeds the 19 KB scratch of an eth prefetcher, so on those two it exercises the single-burst and the large-page
// path respectively rather than the one it is named for.
TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultiPacketPagesStreamedThroughScratch) {
    for (const auto& mesh_device : devices_) {
        TestBufferConfig config = {.num_pages = 32, .page_size = 32 * 1024, .buftype = BufferType::DRAM};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestPageLargerThanAndUnalignedToTransferPage) {
    constexpr uint32_t num_round_robins = 2;
    for (const auto& mesh_device : devices_) {
        TestBufferConfig config = {
            .num_pages = num_round_robins * (mesh_device->allocator()->get_num_banks(BufferType::DRAM)),
            .page_size = DispatchSettings::TRANSFER_PAGE_SIZE + 32,
            .buftype = BufferType::DRAM};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestSinglePageLargerThanMaxPrefetchCommandSize) {
    for (const auto& mesh_device : devices_) {
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        TestBufferConfig config = {
            .num_pages = 1, .page_size = max_prefetch_command_size + 2048, .buftype = BufferType::DRAM};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultiplePagesLargerThanMaxPrefetchCommandSize) {
    for (const auto& mesh_device : devices_) {
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        const uint32_t page_size = max_prefetch_command_size + 2048;
        const uint32_t num_pages =
            std::min(1024u, local_test_functions::max_interleaved_pages(*mesh_device, BufferType::DRAM, page_size));
        TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::DRAM};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

// Page sizes that straddle the thresholds process_relay_paged_cmd picks its scratch layout on: a page that fits in
// one ring buffer streams through the ring, a larger page falls back to the two-buffer split at half the scratch,
// and above the half the command goes to process_relay_paged_cmd_large. A page landing on the wrong side of either
// threshold gets a buffer smaller than a page, which reads zero pages per pass and hangs the prefetcher, so cover
// both boundaries and their neighbors.
//
// Mirrors the derivation in cq_prefetch.cpp. Every size is a multiple of the NoC alignment so the buffer's padded
// page size is the page size the kernel sees, and the aligned-down half is the largest page a buffer read can
// hand to the fallback loop.
static std::vector<uint32_t> relay_paged_scratch_threshold_page_sizes() {
    const uint32_t scratch_db_size = MetalContext::instance().dispatch_mem_map().scratch_db_size();
    const uint32_t alignment = std::max(
        MetalContext::instance().hal().get_alignment(HalMemType::DRAM),
        MetalContext::instance().hal().get_alignment(HalMemType::L1));
    constexpr uint32_t ring_nbuf = 3;
    constexpr uint32_t min_ring_buf_size = 32 * 1024;
    const uint32_t nbuf = (scratch_db_size / ring_nbuf >= min_ring_buf_size) ? ring_nbuf : 2;
    const uint32_t ring_buf_size = (scratch_db_size / nbuf) / alignment * alignment;
    const uint32_t half_size = (scratch_db_size / 2) / alignment * alignment;

    std::vector<uint32_t> page_sizes{
        ring_buf_size - alignment,  // ring, one alignment short of filling a buffer
        ring_buf_size,              // ring, exactly one page per buffer
        ring_buf_size + alignment,  // first page too large for the ring: two-buffer fallback
        half_size,                  // largest page still on the fallback loop
        half_size + alignment,      // first page handed to process_relay_paged_cmd_large
    };
    // The ring collapses to a double buffer on a scratch too small to divide (eth dispatch), where ring_buf_size
    // and half_size name the same threshold.
    std::sort(page_sizes.begin(), page_sizes.end());
    page_sizes.erase(std::unique(page_sizes.begin(), page_sizes.end()), page_sizes.end());
    return page_sizes;
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestPagesAtRelayPagedScratchThresholds) {
    // Pages this large make 8 of them several trips around the deepest ring, so the reads also cover reusing a
    // buffer whose previous write is still outstanding.
    constexpr uint32_t num_pages = 8;
    for (const auto& mesh_device : devices_) {
        for (const uint32_t page_size : relay_paged_scratch_threshold_page_sizes()) {
            TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::DRAM};
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
                mesh_device, mesh_device->mesh_command_queue(0), config);
        }
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestSinglePageLargerThanMaxPrefetchCommandSizeShardedBuffer) {
    const uint32_t page_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size() + 2048;
    for (const auto& mesh_device : devices_) {
        CoreCoord start(0, 0);
        CoreCoord end(0, 0);
        CoreRange cores(start, end);
        ShardSpecBuffer shard_spec = ShardSpecBuffer(
            CoreRangeSet(cores),
            {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
            ShardOrientation::ROW_MAJOR,
            {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
            {1, 1});
        TestBufferConfig config = {
            .num_pages = 1,
            .page_size = page_size,
            .buftype = BufferType::DRAM,
            .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::BLOCK_SHARDED)};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultiplePagesLargerThanMaxPrefetchCommandSizeShardedBuffer) {
    const uint32_t page_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size() + 2048;
    for (const auto& mesh_device : devices_) {
        TestBufferConfig config = {
            .num_pages = 32,
            .page_size = page_size,
            .buftype = BufferType::DRAM,
            .sharding_args = local_test_functions::sharding_args_within_grid(
                CoreCoord(3, 0),
                mesh_device->dram_grid_size(),
                ShardOrientation::ROW_MAJOR,
                {tt::constants::TILE_HEIGHT / 4, tt::constants::TILE_WIDTH / 2},
                {4, 8},
                TensorMemoryLayout::BLOCK_SHARDED)};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(
    UnitMeshCQSingleCardSharedBufferFixture, TestMultipleUnalignedPagesLargerThanMaxPrefetchCommandSizeShardedBuffer) {
    const uint32_t page_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size() + 4;
    for (const auto& mesh_device : devices_) {
        TestBufferConfig config = {
            .num_pages = 32,
            .page_size = page_size,
            .buftype = BufferType::DRAM,
            .sharding_args = local_test_functions::sharding_args_within_grid(
                CoreCoord(3, 0),
                mesh_device->dram_grid_size(),
                ShardOrientation::COL_MAJOR,
                {tt::constants::TILE_HEIGHT / 4, tt::constants::TILE_WIDTH / 2},
                {4, 8},
                TensorMemoryLayout::WIDTH_SHARDED)};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultiplePagesLargerThanMaxPrefetchCommandSizeSubBuffer) {
    for (const auto& mesh_device : devices_) {
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        const uint32_t page_size = max_prefetch_command_size + 2048;
        const uint32_t buffer_size = 40 * page_size;
        const uint32_t region_size = 5 * page_size;
        const uint32_t region_offset = 30 * page_size;

        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

        const BufferRegion region(region_offset, region_size);
        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
        auto src = local_test_functions::generate_arange_vector(region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);
        std::vector<uint32_t> result(region.size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);
        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestSingleUnalignedPageLargerThanMaxPrefetchCommandSize) {
    for (const auto& mesh_device : devices_) {
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        uint32_t unaligned_page_size = max_prefetch_command_size + 4;
        TestBufferConfig config = {.num_pages = 1, .page_size = unaligned_page_size, .buftype = BufferType::DRAM};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultipleUnalignedPagesLargerThanMaxPrefetchCommandSize) {
    for (const auto& mesh_device : devices_) {
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        const uint32_t page_size = max_prefetch_command_size + 4;
        const uint32_t num_pages =
            std::min(1024u, local_test_functions::max_interleaved_pages(*mesh_device, BufferType::DRAM, page_size));
        TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::DRAM};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultipleUnalignedPagesLargerThanMaxPrefetchCommandSizeSubBuffer) {
    for (const auto& mesh_device : devices_) {
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        const uint32_t page_size = max_prefetch_command_size + 4;
        const uint32_t buffer_size = 40 * page_size;
        const uint32_t region_size = 5 * page_size;
        const uint32_t region_offset = 30 * page_size;

        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

        const BufferRegion region(region_offset, region_size);
        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
        auto src = local_test_functions::generate_arange_vector(region.size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);
        vector<uint32_t> result(region.size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);
        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultiplePagesLargerThanMaxPrefetchCommandSizeShardedSubBuffer) {
    const uint32_t page_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size() + 2048;
    const uint32_t buffer_size = 20 * page_size;
    const uint32_t region_size = 5 * page_size;
    const uint32_t region_offset = 9 * page_size;
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size,
            .buffer_type = BufferType::DRAM,
            .sharding_args = local_test_functions::sharding_args_within_grid(
                CoreCoord(4, 0),
                mesh_device->dram_grid_size(),
                ShardOrientation::ROW_MAJOR,
                {tt::constants::TILE_HEIGHT / 2, tt::constants::TILE_WIDTH / 2},
                {5, 4},
                TensorMemoryLayout::WIDTH_SHARDED),
            .bottom_up = false};

        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

        auto buffer = distributed::MeshBuffer::create(
            buffer_config, dram_config, mesh_device.get());

        local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);

        const BufferRegion region(region_offset, region_size);
        auto src = local_test_functions::generate_arange_vector(region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);

        vector<uint32_t> result(region.size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);

        EXPECT_EQ(src, result);
    }
}

TEST_F(
    UnitMeshCQSingleCardSharedBufferFixture,
    TestMultipleUnalignedPagesLargerThanMaxPrefetchCommandSizeShardedSubBuffer) {
    const uint32_t page_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size() + 4;
    const uint32_t buffer_size = 20 * page_size;
    const uint32_t region_size = 5 * page_size;
    const uint32_t region_offset = 9 * page_size;
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size,
            .buffer_type = BufferType::DRAM,
            .sharding_args = local_test_functions::sharding_args_within_grid(
                CoreCoord(4, 0),
                mesh_device->dram_grid_size(),
                ShardOrientation::COL_MAJOR,
                {tt::constants::TILE_HEIGHT / 4, tt::constants::TILE_WIDTH},
                {4, 5},
                TensorMemoryLayout::WIDTH_SHARDED),
            .bottom_up = false};

        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());

        local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);

        const BufferRegion region(region_offset, region_size);
        auto src = local_test_functions::generate_arange_vector(region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);

        vector<uint32_t> result(region.size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);

        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestNon32BAlignedPageSizeForDram) {
    TestBufferConfig config = {.num_pages = 1250, .page_size = 200, .buftype = BufferType::DRAM};

    for (const auto& mesh_device : devices_) {
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestNon32BAlignedPageSizeForDram2) {
    // From stable diffusion read buffer
    TestBufferConfig config = {.num_pages = 8 * 1024, .page_size = 80, .buftype = BufferType::DRAM};

    for (const auto& mesh_device : devices_) {
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

// Requires enqueue write buffer
TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestWrapHostHugepageOnEnqueueReadBuffer) {
    for (const auto& mesh_device : devices_) {
        auto* device = mesh_device->impl().get_devices()[0];
        uint32_t page_size = 2048;
        uint32_t command_issue_region_size = device->sysmem_manager().get_issue_queue_size(0);
        uint32_t cq_start = MetalContext::instance().dispatch_mem_map().get_host_command_queue_addr(
            CommandQueueHostAddrType::UNRESERVED);

        uint32_t max_command_size = command_issue_region_size - cq_start;
        uint32_t buffer = 14240;
        uint32_t buffer_size = max_command_size - buffer;
        uint32_t num_pages = buffer_size / page_size;

        TestBufferConfig buf_config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::DRAM};
        local_test_functions::test_EnqueueWrap_on_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), buf_config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestIssueMultipleReadWriteCommandsForOneBuffer) {
    for (const auto& mesh_device : devices_) {
        auto* device = mesh_device->impl().get_devices()[0];
        uint32_t page_size = 2048;
        uint32_t command_queue_size = device->sysmem_manager().get_cq_size();
        uint32_t num_pages = command_queue_size / page_size;

        TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::DRAM};

        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer<true>(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

// Test that command queue wraps when buffer available space in completion region is less than a page
TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestWrapCompletionQOnInsufficientSpace) {
    uint32_t large_page_size = 8192;  // page size for first and third read
    uint32_t small_page_size = 2048;  // page size for second read

    for (const auto& mesh_device : devices_) {
        auto* device = mesh_device->impl().get_devices()[0];
        uint32_t command_completion_region_size = device->sysmem_manager().get_completion_queue_size(0);

        uint32_t first_buffer_size =
            tt::round_up(static_cast<uint32_t>(command_completion_region_size * 0.95), large_page_size);

        uint32_t space_after_first_buffer = command_completion_region_size - first_buffer_size;
        // leave only small_page_size * 2 B of space in the completion queue
        uint32_t num_pages_second_buffer = (space_after_first_buffer / small_page_size) - 2;

        distributed::DeviceLocalBufferConfig dram_config1{
            .page_size = large_page_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config1{.size = first_buffer_size};

        auto buff_1 = distributed::MeshBuffer::create(buffer_config1, dram_config1, mesh_device.get());

        auto src_1 = local_test_functions::generate_arange_vector(buff_1->size());
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), buff_1, src_1, distributed::MeshCoordinate(0, 0), false);
        vector<uint32_t> result_1(first_buffer_size / sizeof(uint32_t));
        distributed::ReadShard(
            mesh_device->mesh_command_queue(0), result_1, buff_1, distributed::MeshCoordinate(0, 0), true);
        EXPECT_EQ(src_1, result_1);

        distributed::DeviceLocalBufferConfig dram_config2{
            .page_size = small_page_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config2{.size = num_pages_second_buffer * small_page_size};

        auto buff_2 = distributed::MeshBuffer::create(buffer_config2, dram_config2, mesh_device.get());
        auto src_2 = local_test_functions::generate_arange_vector(buff_2->size());

        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), buff_2, src_2, distributed::MeshCoordinate(0, 0), false);
        vector<uint32_t> result_2(num_pages_second_buffer * small_page_size / sizeof(uint32_t));
        distributed::ReadShard(
            mesh_device->mesh_command_queue(0), result_2, buff_2, distributed::MeshCoordinate(0, 0), true);
        EXPECT_EQ(src_2, result_2);

        distributed::DeviceLocalBufferConfig dram_config3{
            .page_size = large_page_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config3{.size = 32 * large_page_size};

        auto buff_3 = distributed::MeshBuffer::create(buffer_config3, dram_config3, mesh_device.get());
        auto src_3 = local_test_functions::generate_arange_vector(buff_3->size());

        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), buff_3, src_3, distributed::MeshCoordinate(0, 0), false);
        vector<uint32_t> result_3(32 * large_page_size / sizeof(uint32_t));
        distributed::ReadShard(
            mesh_device->mesh_command_queue(0), result_3, buff_3, distributed::MeshCoordinate(0, 0), true);
        EXPECT_EQ(src_3, result_3);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadWriteShardedSubBuffer) {
    const uint32_t page_size = 256;
    const uint32_t buffer_size = 64 * page_size;
    const BufferRegion region(256, 512);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size,
            .buffer_type = BufferType::DRAM,
            .sharding_args = local_test_functions::sharding_args_within_grid(
                CoreCoord(5, 0),
                mesh_device->dram_grid_size(),
                ShardOrientation::ROW_MAJOR,
                {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
                {8, 8},
                TensorMemoryLayout::BLOCK_SHARDED),
            .bottom_up = false};

        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());

        local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);

        vector<uint32_t> src = local_test_functions::generate_arange_vector(region.size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);

        vector<uint32_t> result(region.size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);

        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadWriteSubBuffer) {
    const uint32_t page_size = 256;
    const uint32_t buffer_size = 64 * page_size;
    const BufferRegion region(256, 512);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());

        local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);

        vector<uint32_t> src = local_test_functions::generate_arange_vector(region.size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);

        vector<uint32_t> result(region.size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);

        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadWriteSubBufferLargeOffset) {
    const uint32_t page_size = 4;
    const uint32_t buffer_size = (0xFFFF + 50000) * 2 * page_size;
    const BufferRegion region(((2 * 0xFFFF) + 25000) * page_size, 32);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());

        local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);

        vector<uint32_t> src = local_test_functions::generate_arange_vector(region.size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);
        vector<uint32_t> result(region.size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);

        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadBufferWriteSubBuffer) {
    const uint32_t page_size = 128;
    const uint32_t buffer_size = 100 * page_size;
    const uint32_t buffer_region_offset = 50 * page_size;
    const uint32_t buffer_region_size = 128;
    const BufferRegion region(buffer_region_offset, buffer_region_size);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());

        local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);

        auto src = local_test_functions::generate_arange_vector(buffer_region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);
        vector<uint32_t> read_buf_result(buffer_region_size / sizeof(uint32_t));
        distributed::ReadShard(
            mesh_device->mesh_command_queue(0), read_buf_result, buffer, distributed::MeshCoordinate(0, 0), true);
        vector<uint32_t> result;
        for (uint32_t i = buffer_region_offset / sizeof(uint32_t);
             i < (buffer_region_offset + buffer_region_size) / sizeof(uint32_t);
             i++) {
            result.push_back(read_buf_result[i]);
        }
        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadSubBufferWriteBuffer) {
    const uint32_t page_size = 128;
    const uint32_t buffer_size = 100 * page_size;
    const uint32_t buffer_region_offset = 50 * page_size;
    const uint32_t buffer_region_size = 128;
    const BufferRegion region(buffer_region_offset, buffer_region_size);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};

        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
        auto src = local_test_functions::generate_arange_vector(buffer_size);
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), buffer, src, distributed::MeshCoordinate(0, 0), false);
        vector<uint32_t> result(buffer_region_size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);
        vector<uint32_t> expected_result;
        for (uint32_t i = buffer_region_offset / sizeof(uint32_t);
             i < (buffer_region_offset + buffer_region_size) / sizeof(uint32_t);
             i++) {
            expected_result.push_back(src[i]);
        }
        EXPECT_EQ(expected_result, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadSubBufferInvalidRegion) {
    const uint32_t page_size = 4;
    const uint32_t buffer_size = 100 * page_size;
    const uint32_t buffer_region_offset = 25 * page_size;
    const uint32_t buffer_region_size = buffer_size;
    const BufferRegion region(buffer_region_offset, buffer_region_size);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
        vector<uint32_t> result(buffer_region_size / sizeof(uint32_t));
        EXPECT_ANY_THROW(local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true));
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestWriteSubBufferInvalidRegion) {
    const uint32_t page_size = 4;
    const uint32_t buffer_size = 100 * page_size;
    const uint32_t buffer_region_offset = 25 * page_size;
    const uint32_t buffer_region_size = buffer_size;
    const BufferRegion region(buffer_region_offset, buffer_region_size);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
        auto src = local_test_functions::generate_arange_vector(buffer_region_size);
        EXPECT_ANY_THROW(local_test_functions::EnqueueWriteMeshSubBuffer(
            mesh_device->mesh_command_queue(0), buffer, src, region, true));
    }
}

// Test that command queue wraps when buffer read needs to be split into multiple enqueue_read_buffer commands and
// available space in completion region is less than a page
TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestWrapCompletionQOnInsufficientSpace2) {
    // Using default 75-25 issue and completion queue split
    for (const auto& mesh_device : devices_) {
        auto* device = mesh_device->impl().get_devices()[0];
        uint32_t command_completion_region_size = device->sysmem_manager().get_completion_queue_size(0);

        uint32_t num_pages_buff_1 = 9;
        uint32_t page_size_buff_1 = 2048;
        distributed::DeviceLocalBufferConfig dram_config1{
            .page_size = page_size_buff_1, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config1{.size = num_pages_buff_1 * page_size_buff_1};
        auto buff_1 = distributed::MeshBuffer::create(buffer_config1, dram_config1, mesh_device.get());
        uint32_t space_after_buff_1 = command_completion_region_size - buff_1->size();

        uint32_t page_size = 8192;
        uint32_t desired_remaining_space_before_wrap = 6144;
        uint32_t avail_space_for_wrapping_buffer = space_after_buff_1 - desired_remaining_space_before_wrap;
        uint32_t num_pages_for_wrapping_buffer = (avail_space_for_wrapping_buffer / page_size) + 4;

        auto src_1 = local_test_functions::generate_arange_vector(buff_1->size());
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), buff_1, src_1, distributed::MeshCoordinate(0, 0), false);
        vector<uint32_t> result_1(buff_1->size() / sizeof(uint32_t));
        distributed::ReadShard(
            mesh_device->mesh_command_queue(0), result_1, buff_1, distributed::MeshCoordinate(0, 0), true);
        EXPECT_EQ(src_1, result_1);

        distributed::DeviceLocalBufferConfig dram_config2{
            .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config2{.size = num_pages_for_wrapping_buffer * page_size};

        auto wrap_buff = distributed::MeshBuffer::create(buffer_config2, dram_config2, mesh_device.get());
        auto src_2 = local_test_functions::generate_arange_vector(wrap_buff->size());
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), wrap_buff, src_2, distributed::MeshCoordinate(0, 0), false);
        vector<uint32_t> result_2(wrap_buff->size() / sizeof(uint32_t));
        distributed::ReadShard(
            mesh_device->mesh_command_queue(0), result_2, wrap_buff, distributed::MeshCoordinate(0, 0), true);
        EXPECT_EQ(src_2, result_2);
    }
}

// TODO: add test for wrapping with non aligned page sizes

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, WriteOneTileToDramBank0) {
    TestBufferConfig config = {.num_pages = 1, .page_size = 2048, .buftype = BufferType::DRAM};
    for (const auto& mesh_device : devices_) {
        log_info(tt::LogTest, "Running On Device {}", mesh_device->get_device_ids()[0]);
        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, WriteOneTileToAllDramBanks) {
    for (const auto& mesh_device : devices_) {
        const auto device_id = mesh_device->get_device_ids()[0];
        log_info(tt::LogTest, "Running On Device {}", device_id);
        TestBufferConfig config = {
            .num_pages = uint32_t(mesh_device->allocator()->get_num_banks(BufferType::DRAM)),
            .page_size = 2048,
            .buftype = BufferType::DRAM};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config))
            << "Failed on device " << device_id;
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, WriteOneTileAcrossAllDramBanksTwiceRoundRobin) {
    constexpr uint32_t num_round_robins = 2;
    for (const auto& mesh_device : devices_) {
        const auto device_id = mesh_device->get_device_ids()[0];
        log_info(tt::LogTest, "Running On Device {}", device_id);
        TestBufferConfig config = {
            .num_pages = num_round_robins * (mesh_device->allocator()->get_num_banks(BufferType::DRAM)),
            .page_size = 2048,
            .buftype = BufferType::DRAM};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config))
            << "Failed on device " << device_id;
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, Sending131072Pages) {
    TestBufferConfig config = {.num_pages = 131072, .page_size = 128, .buftype = BufferType::DRAM};
    for (const auto& mesh_device : devices_) {
        const auto device_id = mesh_device->get_device_ids()[0];
        log_info(tt::LogTest, "Running On Device {}", device_id);
        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config))
            << "Failed on device " << device_id;
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, TestNon32BAlignedPageSizeForDram) {
    for (const auto& mesh_device : devices_) {
        const auto device_id = mesh_device->get_device_ids()[0];
        log_info(tt::LogTest, "Running On Device {}", device_id);
        TestBufferConfig config = {.num_pages = 1250, .page_size = 200, .buftype = BufferType::DRAM};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config))
            << "Failed on device " << device_id;
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, TestNon32BAlignedPageSizeForDram2) {
    for (const auto& mesh_device : devices_) {
        const auto device_id = mesh_device->get_device_ids()[0];
        log_info(tt::LogTest, "Running On Device {}", device_id);
        TestBufferConfig config = {.num_pages = 8 * 1024, .page_size = 80, .buftype = BufferType::DRAM};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config))
            << "Failed on device " << device_id;
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, TestIssueMultipleReadWriteCommandsForOneBuffer) {
    for (const auto& mesh_device : devices_) {
        const auto device_id = mesh_device->get_device_ids()[0];
        auto* device = mesh_device->impl().get_devices()[0];
        log_info(tt::LogTest, "Running On Device {}", device_id);
        uint32_t page_size = 2048;
        uint32_t command_queue_size = device->sysmem_manager().get_cq_size();
        uint32_t num_pages = command_queue_size / page_size;

        TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::DRAM};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config))
            << "Failed on device " << device_id;
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, TestNon32BAlignedPageSizeForDramWrapsAcrossBanksAndTransactions) {
    constexpr uint32_t page_size = 200;
    const uint32_t max_prefetch_command_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
    for (const auto& mesh_device : devices_) {
        log_info(tt::LogTest, "Running On Device {}", mesh_device->get_device_ids()[0]);
        const uint32_t num_banks = mesh_device->allocator()->get_num_banks(BufferType::DRAM);
        const uint32_t num_pages = std::max(4 * num_banks, (max_prefetch_command_size / page_size) + num_banks);
        TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::DRAM};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, TestSubBufferReadCrossesRelayPageBoundary) {
    constexpr uint32_t relay_page_boundary = 0xFF;
    constexpr uint32_t page_size = 200;
    constexpr uint32_t buffer_num_pages = relay_page_boundary + 8;
    constexpr uint32_t region_num_pages = 4;
    constexpr std::array<uint32_t, 3> region_start_pages = {
        relay_page_boundary - 1, relay_page_boundary, relay_page_boundary + 1};

    for (const auto& mesh_device : devices_) {
        log_info(tt::LogTest, "Running On Device {}", mesh_device->get_device_ids()[0]);
        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue_sub_buffer(
            mesh_device, cqs, page_size, buffer_num_pages, region_start_pages, region_num_pages, BufferType::DRAM));
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, TestLargeSubBufferReadPastRebaseBoundary) {
    constexpr uint32_t relay_page_boundary = 0xFF;
    constexpr uint32_t page_size = 2048;
    constexpr uint32_t buffer_num_pages = relay_page_boundary + 128;
    constexpr uint32_t region_start_page = relay_page_boundary + 1;
    constexpr uint32_t region_num_pages = 64;

    for (const auto& mesh_device : devices_) {
        const auto device_id = mesh_device->get_device_ids()[0];
        log_info(tt::LogTest, "Running on Device {}", device_id);
        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        bool pass = local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue_single_sub_buffer(
            mesh_device, cqs, page_size, buffer_num_pages, region_start_page, region_num_pages, BufferType::DRAM);
        EXPECT_TRUE(pass) << "Large sub-buffer read past rebase boundary failed on device " << device_id;
    }
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, WriteOneTileToDramBank0) {
    auto mesh_device = this->device_;
    TestBufferConfig config = {.num_pages = 1, .page_size = 2048, .buftype = BufferType::DRAM};
    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, WriteOneTileToAllDramBanks) {
    auto mesh_device = this->device_;
    TestBufferConfig config = {
        .num_pages = uint32_t(mesh_device->allocator()->get_num_banks(BufferType::DRAM)),
        .page_size = 2048,
        .buftype = BufferType::DRAM};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, WriteOneTileAcrossAllDramBanksTwiceRoundRobin) {
    auto mesh_device = this->device_;
    constexpr uint32_t num_round_robins = 2;
    TestBufferConfig config = {
        .num_pages = num_round_robins * (mesh_device->allocator()->get_num_banks(BufferType::DRAM)),
        .page_size = 2048,
        .buftype = BufferType::DRAM};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, Sending131072Pages) {
    auto mesh_device = this->device_;
    // Was a failing case where we used to accidentally program cb num pages to be total
    // pages instead of cb num pages.
    TestBufferConfig config = {.num_pages = 131072, .page_size = 128, .buftype = BufferType::DRAM};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, TestNon32BAlignedPageSizeForDram) {
    auto mesh_device = this->device_;
    TestBufferConfig config = {.num_pages = 1250, .page_size = 200, .buftype = BufferType::DRAM};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, TestNon32BAlignedPageSizeForDram2) {
    auto mesh_device = this->device_;
    // From stable diffusion read buffer
    TestBufferConfig config = {.num_pages = 8 * 1024, .page_size = 80, .buftype = BufferType::DRAM};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, TestIssueMultipleReadWriteCommandsForOneBuffer) {
    auto mesh_device = this->device_;
    uint32_t page_size = 2048;
    const auto device_id = mesh_device->get_device_ids()[0];
    uint16_t channel = tt::tt_metal::MetalContext::instance().get_cluster().get_assigned_channel_for_device(device_id);
    const SystemMemoryManager& sysmem_manager = mesh_device->impl().get_devices()[0]->sysmem_manager();
    uint32_t command_queue_size =
        sysmem_manager.is_dram_backed()
            ? sysmem_manager.get_cq_size()
            : tt::tt_metal::MetalContext::instance().get_cluster().get_host_channel_size(device_id, channel);
    uint32_t num_pages = command_queue_size / page_size;

    TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::DRAM};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, TestNon32BAlignedPageSizeForDramWrapsAcrossBanksAndTransactions) {
    auto mesh_device = this->device_;
    constexpr uint32_t page_size = 200;
    const uint32_t max_prefetch_command_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
    const uint32_t num_banks = mesh_device->allocator()->get_num_banks(BufferType::DRAM);
    const uint32_t num_pages = std::max(4 * num_banks, (max_prefetch_command_size / page_size) + num_banks);
    TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::DRAM};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, TestSubBufferReadCrossesRelayPageBoundary) {
    auto mesh_device = this->device_;
    constexpr uint32_t relay_page_boundary = 0xFF;
    constexpr uint32_t page_size = 200;
    constexpr uint32_t buffer_num_pages = relay_page_boundary + 8;
    constexpr uint32_t region_num_pages = 4;
    constexpr std::array<uint32_t, 3> region_start_pages = {
        relay_page_boundary - 1, relay_page_boundary, relay_page_boundary + 1};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue_sub_buffer(
        mesh_device, cqs, page_size, buffer_num_pages, region_start_pages, region_num_pages, BufferType::DRAM));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, TestLargeSubBufferReadPastRebaseBoundary) {
    auto mesh_device = this->device_;
    constexpr uint32_t relay_page_boundary = 0xFF;
    constexpr uint32_t page_size = 2048;
    constexpr uint32_t buffer_num_pages = relay_page_boundary + 128;
    constexpr uint32_t region_start_page = relay_page_boundary + 1;
    constexpr uint32_t region_num_pages = 64;

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue_single_sub_buffer(
        mesh_device, cqs, page_size, buffer_num_pages, region_start_page, region_num_pages, BufferType::DRAM));
}

TEST_F(UnitMeshCQMultiDeviceBufferFixture, TestMultipleUnalignedPagesLargerThanMaxPrefetchCommandSize) {
    for (const auto& mesh_device : devices_) {
        log_info(tt::LogTest, "Running On Device {}", mesh_device->get_device_ids()[0]);
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        TestBufferConfig config = {
            .num_pages = 50, .page_size = max_prefetch_command_size + 4, .buftype = BufferType::DRAM};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
    }
}

}  // end namespace dram_tests

namespace l1_tests {

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadWriteShardedSubBufferForL1) {
    const uint32_t max_buffer_size = 152;
    const std::vector<ShardedSubBufferStressTestConfig>& configs =
        local_test_functions::generate_sharded_sub_buffer_test_configs(max_buffer_size);
    // ~250k configs: run every 127th config of each buffer and page size. 127 is prime, so the sample still covers
    // every core grid, layout and orientation.
    constexpr size_t config_stride = 127;
    for (const auto& mesh_device : devices_) {
        size_t index_in_sizes = 0;
        for (size_t config_idx = 0; config_idx < configs.size(); config_idx++) {
            const ShardedSubBufferStressTestConfig& config = configs[config_idx];
            if (config_idx > 0 && (config.buffer_size != configs[config_idx - 1].buffer_size ||
                                   config.page_size != configs[config_idx - 1].page_size)) {
                index_in_sizes = 0;
            }
            if (index_in_sizes++ % config_stride != 0) {
                continue;
            }
            log_debug(
                tt::LogTest,
                "buffer_size: {} page_size: {} region_offset: {} region_size: {} shard_shape: [{}, {}] "
                "page_shape: [{}, {}] tensor2d_shape_in_pages: [{}, {}] layout: {} orientation: {} cores: {}",
                config.buffer_size,
                config.page_size,
                config.region_offset,
                config.region_size,
                config.shard_shape.height(),
                config.shard_shape.width(),
                config.page_shape.height(),
                config.page_shape.width(),
                config.tensor2d_shape_in_pages.height(),
                config.tensor2d_shape_in_pages.width(),
                enchantum::to_string(config.layout).data(),
                enchantum::to_string(config.orientation).data(),
                config.cores.str());

            ShardSpecBuffer shard_spec = ShardSpecBuffer(
                config.cores,
                {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
                config.orientation,
                config.page_shape,
                config.tensor2d_shape_in_pages);

            distributed::DeviceLocalBufferConfig l1_config{
                .page_size = config.page_size, .buffer_type = BufferType::L1, .bottom_up = false};
            const distributed::ReplicatedBufferConfig buffer_config{.size = config.buffer_size};
            auto buffer = distributed::MeshBuffer::create(buffer_config, l1_config, mesh_device.get());

            local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);

            const BufferRegion region(config.region_offset, config.region_size);
            vector<uint32_t> src = local_test_functions::generate_arange_vector(config.region_size);
            local_test_functions::EnqueueWriteMeshSubBuffer(
                mesh_device->mesh_command_queue(0), buffer, src, region, false);
            vector<uint32_t> result(region.size / sizeof(uint32_t));
            local_test_functions::EnqueueReadMeshSubBuffer(
                mesh_device->mesh_command_queue(0), result, buffer, region, true);
            EXPECT_EQ(src, result);
        }
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultipleNonOverlappingWritesShardedSubBufferForL1) {
    const uint32_t page_size = 64;
    const uint32_t buffer_size = 16 * page_size;
    const uint32_t buffer_region_size = 4 * page_size;
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig l1_config{
            .page_size = page_size,
            .buffer_type = BufferType::L1,
            .sharding_args = local_test_functions::sharding_args_within_grid(
                CoreCoord(5, 5),
                mesh_device->compute_with_storage_grid_size(),
                ShardOrientation::ROW_MAJOR,
                {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
                {16, 1},
                TensorMemoryLayout::WIDTH_SHARDED),
            .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(buffer_config, l1_config, mesh_device.get());

        local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);

        vector<uint32_t> ones(buffer_region_size / sizeof(uint32_t), 1);
        BufferRegion region(0, buffer_region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(
            mesh_device->mesh_command_queue(0), buffer, ones, region, false);

        vector<uint32_t> twos(buffer_region_size / sizeof(uint32_t), 2);
        region = BufferRegion(buffer_region_size, buffer_region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(
            mesh_device->mesh_command_queue(0), buffer, twos, region, false);

        vector<uint32_t> threes(buffer_region_size / sizeof(uint32_t), 3);
        region = BufferRegion(buffer_region_size * 2, buffer_region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(
            mesh_device->mesh_command_queue(0), buffer, threes, region, false);

        vector<uint32_t> fours(buffer_region_size / sizeof(uint32_t), 4);
        region = BufferRegion(buffer_region_size * 3, buffer_region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(
            mesh_device->mesh_command_queue(0), buffer, fours, region, false);

        vector<uint32_t> expected;
        expected.reserve(buffer_size / sizeof(uint32_t));

        expected.insert(expected.end(), ones.begin(), ones.end());
        expected.insert(expected.end(), twos.begin(), twos.end());
        expected.insert(expected.end(), threes.begin(), threes.end());
        expected.insert(expected.end(), fours.begin(), fours.end());

        vector<uint32_t> result(buffer_size / sizeof(uint32_t));
        distributed::ReadShard(
            mesh_device->mesh_command_queue(0), result, buffer, distributed::MeshCoordinate(0, 0), true);

        EXPECT_EQ(expected, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultiplePagesLargerThanMaxPrefetchCommandSizeForL1) {
    for (const auto& mesh_device : devices_) {
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        const uint32_t page_size = max_prefetch_command_size + 2048;
        const uint32_t num_pages =
            std::min(30u, local_test_functions::max_interleaved_pages(*mesh_device, BufferType::L1, page_size));
        TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::L1};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultiplePagesLargerThanMaxPrefetchCommandSizeForL1ShardedBuffer) {
    const uint32_t page_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size() + 2048;
    for (const auto& mesh_device : devices_) {
        const BufferShardingArgs sharding_args = local_test_functions::sharding_args_within_grid(
            CoreCoord(4, 4),
            mesh_device->compute_with_storage_grid_size(),
            ShardOrientation::COL_MAJOR,
            {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
            {5, 5},
            TensorMemoryLayout::BLOCK_SHARDED);
        if (sharding_args.shard_spec()->num_pages() >
            local_test_functions::max_pages_per_bank(*mesh_device, BufferType::L1, page_size)) {
            GTEST_SKIP() << "a shard does not fit in one L1 bank";
        }
        TestBufferConfig config = {
            .num_pages = 25, .page_size = page_size, .buftype = BufferType::L1, .sharding_args = sharding_args};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestSingleUnalignedPageLargerThanMaxPrefetchCommandSizeForL1) {
    for (const auto& mesh_device : devices_) {
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        TestBufferConfig config = {
            .num_pages = 1, .page_size = max_prefetch_command_size + 4, .buftype = BufferType::L1};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultipleUnalignedPagesLargerThanMaxPrefetchCommandSizeForL1) {
    for (const auto& mesh_device : devices_) {
        const uint32_t max_prefetch_command_size =
            MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        const uint32_t page_size = max_prefetch_command_size + 4;
        const uint32_t num_pages =
            std::min(30u, local_test_functions::max_interleaved_pages(*mesh_device, BufferType::L1, page_size));
        TestBufferConfig config = {.num_pages = num_pages, .page_size = page_size, .buftype = BufferType::L1};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(
    UnitMeshCQSingleCardSharedBufferFixture,
    TestMultipleUnalignedPagesLargerThanMaxPrefetchCommandSizeForL1ShardedBuffer) {
    const uint32_t page_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size() + 4;
    for (const auto& mesh_device : devices_) {
        const BufferShardingArgs sharding_args = local_test_functions::sharding_args_within_grid(
            CoreCoord(3, 3),
            mesh_device->compute_with_storage_grid_size(),
            ShardOrientation::ROW_MAJOR,
            {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH / 2},
            {8, 4},
            TensorMemoryLayout::WIDTH_SHARDED);
        if (sharding_args.shard_spec()->num_pages() >
            local_test_functions::max_pages_per_bank(*mesh_device, BufferType::L1, page_size)) {
            GTEST_SKIP() << "a shard does not fit in one L1 bank";
        }
        TestBufferConfig config = {
            .num_pages = 32, .page_size = page_size, .buftype = BufferType::L1, .sharding_args = sharding_args};
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(
    UnitMeshCQSingleCardSharedBufferFixture,
    TestMultipleUnalignedPagesLargerThanMaxPrefetchCommandSizeForL1ShardedSubBuffer) {
    const uint32_t page_size = MetalContext::instance().dispatch_mem_map().max_prefetch_command_size() + 4;
    const uint32_t buffer_size = 32 * page_size;
    const uint32_t region_offset = 16 * page_size;
    const uint32_t region_size = 16 * page_size;
    for (const auto& mesh_device : devices_) {
        const BufferShardingArgs sharding_args = local_test_functions::sharding_args_within_grid(
            CoreCoord(3, 3),
            mesh_device->compute_with_storage_grid_size(),
            ShardOrientation::ROW_MAJOR,
            {tt::constants::TILE_HEIGHT / 2, tt::constants::TILE_WIDTH},
            {16, 2},
            TensorMemoryLayout::HEIGHT_SHARDED);
        if (sharding_args.shard_spec()->num_pages() >
            local_test_functions::max_pages_per_bank(*mesh_device, BufferType::L1, page_size)) {
            GTEST_SKIP() << "a shard does not fit in one L1 bank";
        }

        distributed::DeviceLocalBufferConfig l1_config{
            .page_size = page_size, .buffer_type = BufferType::L1, .sharding_args = sharding_args, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(buffer_config, l1_config, mesh_device.get());

        local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);

        const BufferRegion region(region_offset, region_size);
        auto src = local_test_functions::generate_arange_vector(region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);

        vector<uint32_t> result(region_size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);

        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestMultipleNonOverlappingReadsShardedSubBufferForL1) {
    const uint32_t page_size = 64;
    const uint32_t buffer_size = 16 * page_size;
    const uint32_t buffer_region_size = buffer_size / 4;
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig l1_config{
            .page_size = page_size,
            .buffer_type = BufferType::L1,
            .sharding_args = local_test_functions::sharding_args_within_grid(
                CoreCoord(5, 5),
                mesh_device->compute_with_storage_grid_size(),
                ShardOrientation::ROW_MAJOR,
                {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
                {8, 2},
                TensorMemoryLayout::BLOCK_SHARDED),
            .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(buffer_config, l1_config, mesh_device.get());

        vector<uint32_t> expected = local_test_functions::generate_arange_vector(buffer_size);
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), buffer, expected, distributed::MeshCoordinate(0, 0), true);

        vector<uint32_t> first_read(buffer_region_size / sizeof(uint32_t));
        BufferRegion region(0, buffer_region_size);
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), first_read, buffer, region, false);

        vector<uint32_t> second_read(buffer_region_size / sizeof(uint32_t));
        region = BufferRegion(buffer_region_size, buffer_region_size);
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), second_read, buffer, region, false);

        vector<uint32_t> third_read(buffer_region_size / sizeof(uint32_t));
        region = BufferRegion(buffer_region_size * 2, buffer_region_size);
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), third_read, buffer, region, false);

        vector<uint32_t> fourth_read(buffer_region_size / sizeof(uint32_t));
        region = BufferRegion(buffer_region_size * 3, buffer_region_size);
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), fourth_read, buffer, region, false);

        mesh_device->mesh_command_queue(0).finish();

        vector<uint32_t> result;
        result.reserve(buffer_size / sizeof(uint32_t));

        result.insert(result.end(), first_read.begin(), first_read.end());
        result.insert(result.end(), second_read.begin(), second_read.end());
        result.insert(result.end(), third_read.begin(), third_read.end());
        result.insert(result.end(), fourth_read.begin(), fourth_read.end());

        EXPECT_EQ(expected, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadWriteShardedSubBufferMultiplePagesPerShardForL1) {
    const uint32_t page_size = 64;
    const uint32_t buffer_size = page_size * 16;
    const uint32_t buffer_region_offset = page_size * 3;
    const uint32_t buffer_region_size = page_size * 7;
    vector<uint32_t> src = local_test_functions::generate_arange_vector(buffer_region_size);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig l1_config{
            .page_size = page_size,
            .buffer_type = BufferType::L1,
            .sharding_args = local_test_functions::sharding_args_within_grid(
                CoreCoord(3, 3),
                mesh_device->compute_with_storage_grid_size(),
                ShardOrientation::COL_MAJOR,
                {tt::constants::TILE_HEIGHT / 4, tt::constants::TILE_WIDTH / 2},
                {8, 2},
                TensorMemoryLayout::BLOCK_SHARDED),
            .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(buffer_config, l1_config, mesh_device.get());
        local_test_functions::clear_buffer(mesh_device->mesh_command_queue(0), buffer);
        const BufferRegion region(buffer_region_offset, buffer_region_size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);
        vector<uint32_t> result(buffer_region_size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);
        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadWriteSubBufferForL1) {
    const uint32_t page_size = 256;
    const uint32_t buffer_size = 128 * page_size;
    const BufferRegion region(2 * page_size, 2048);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig l1_config{
            .page_size = page_size, .buffer_type = BufferType::L1, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(buffer_config, l1_config, mesh_device.get());
        auto src = local_test_functions::generate_arange_vector(region.size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);
        vector<uint32_t> result(region.size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);
        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestReadWriteSubBufferLargeOffsetForL1) {
    const uint32_t page_size = 256;
    const uint32_t buffer_size = 512 * page_size;
    const BufferRegion region(400 * page_size, 2048);
    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig l1_config{
            .page_size = page_size, .buffer_type = BufferType::L1, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(buffer_config, l1_config, mesh_device.get());
        auto src = local_test_functions::generate_arange_vector(region.size);
        local_test_functions::EnqueueWriteMeshSubBuffer(mesh_device->mesh_command_queue(0), buffer, src, region, false);
        vector<uint32_t> result(region.size / sizeof(uint32_t));
        local_test_functions::EnqueueReadMeshSubBuffer(
            mesh_device->mesh_command_queue(0), result, buffer, region, true);
        EXPECT_EQ(src, result);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, WriteOneTileToL1Bank0) {
    TestBufferConfig config = {.num_pages = 1, .page_size = 2048, .buftype = BufferType::L1};
    for (const auto& mesh_device : devices_) {
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, WriteOneTileToAllL1Banks) {
    for (const auto& mesh_device : devices_) {
        auto compute_with_storage_grid = mesh_device->compute_with_storage_grid_size();
        TestBufferConfig config = {
            .num_pages = uint32_t(compute_with_storage_grid.x * compute_with_storage_grid.y),
            .page_size = 2048,
            .buftype = BufferType::L1};

        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, WriteOneTileToAllL1BanksTwiceRoundRobin) {
    for (const auto& mesh_device : devices_) {
        auto compute_with_storage_grid = mesh_device->compute_with_storage_grid_size();
        TestBufferConfig config = {
            .num_pages = 2 * uint32_t(compute_with_storage_grid.x * compute_with_storage_grid.y),
            .page_size = 2048,
            .buftype = BufferType::L1};

        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestNon32BAlignedPageSizeForL1) {
    TestBufferConfig config = {.num_pages = 1250, .page_size = 200, .buftype = BufferType::L1};

    for (const auto& mesh_device : devices_) {
        auto* device = mesh_device->impl().get_devices()[0];
        if (device->is_mmio_capable()) {
            continue;
        }
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestBackToBackNon32BAlignedPageSize) {
    constexpr BufferType buff_type = BufferType::L1;

    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig l1_config1{.page_size = 100, .buffer_type = buff_type, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config1{.size = 125000};
        auto bufa = distributed::MeshBuffer::create(buffer_config1, l1_config1, mesh_device.get());
        auto src_a = local_test_functions::generate_arange_vector(bufa->size());
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), bufa, src_a, distributed::MeshCoordinate(0, 0), false);

        distributed::DeviceLocalBufferConfig l1_config2{.page_size = 152, .buffer_type = buff_type, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config2{.size = 152000};
        auto bufb = distributed::MeshBuffer::create(buffer_config2, l1_config2, mesh_device.get());
        auto src_b = local_test_functions::generate_arange_vector(bufb->size());
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), bufb, src_b, distributed::MeshCoordinate(0, 0), false);

        vector<uint32_t> result_a(bufa->size() / sizeof(uint32_t));
        distributed::ReadShard(
            mesh_device->mesh_command_queue(0), result_a, bufa, distributed::MeshCoordinate(0, 0), true);

        vector<uint32_t> result_b(bufb->size() / sizeof(uint32_t));
        distributed::ReadShard(
            mesh_device->mesh_command_queue(0), result_b, bufb, distributed::MeshCoordinate(0, 0), true);

        EXPECT_EQ(src_a, result_a);
        EXPECT_EQ(src_b, result_b);
    }
}

// This case was failing for FD v1.3 design
TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestLargeBuffer4096BPageSize) {
    for (const auto& mesh_device : devices_) {
        TestBufferConfig config = {.num_pages = 512, .page_size = 4096, .buftype = BufferType::L1};

        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer(
            mesh_device, mesh_device->mesh_command_queue(0), config);
    }
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, WriteOneTileToL1Bank0) {
    auto mesh_device = this->device_;
    TestBufferConfig config = {.num_pages = 1, .page_size = 2048, .buftype = BufferType::L1};
    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, WriteOneTileToAllL1Banks) {
    auto mesh_device = this->device_;
    auto compute_with_storage_grid = mesh_device->compute_with_storage_grid_size();
    TestBufferConfig config = {
        .num_pages = uint32_t(compute_with_storage_grid.x * compute_with_storage_grid.y),
        .page_size = 2048,
        .buftype = BufferType::L1};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, WriteOneTileToAllL1BanksTwiceRoundRobin) {
    auto mesh_device = this->device_;
    auto compute_with_storage_grid = mesh_device->compute_with_storage_grid_size();
    TestBufferConfig config = {
        .num_pages = 2 * uint32_t(compute_with_storage_grid.x * compute_with_storage_grid.y),
        .page_size = 2048,
        .buftype = BufferType::L1};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQSingleDeviceBufferFixture, TestNon32BAlignedPageSizeForL1) {
    auto mesh_device = this->device_;
    TestBufferConfig config = {.num_pages = 1250, .page_size = 200, .buftype = BufferType::L1};

    distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
    distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
    vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
    EXPECT_TRUE(
        local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, WriteOneTileToL1Bank0) {
    for (const auto& mesh_device : devices_) {
        log_info(tt::LogTest, "Running On Device {}", mesh_device->get_device_ids()[0]);
        TestBufferConfig config = {.num_pages = 1, .page_size = 2048, .buftype = BufferType::L1};
        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, WriteOneTileToAllL1Banks) {
    for (const auto& mesh_device : devices_) {
        log_info(tt::LogTest, "Running On Device {}", mesh_device->get_device_ids()[0]);
        auto compute_with_storage_grid = mesh_device->compute_with_storage_grid_size();
        TestBufferConfig config = {
            .num_pages = uint32_t(compute_with_storage_grid.x * compute_with_storage_grid.y),
            .page_size = 2048,
            .buftype = BufferType::L1};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, WriteOneTileToAllL1BanksTwiceRoundRobin) {
    for (const auto& mesh_device : devices_) {
        log_info(tt::LogTest, "Running On Device {}", mesh_device->get_device_ids()[0]);
        auto compute_with_storage_grid = mesh_device->compute_with_storage_grid_size();

        TestBufferConfig config = {
            .num_pages = 2 * uint32_t(compute_with_storage_grid.x * compute_with_storage_grid.y),
            .page_size = 2048,
            .buftype = BufferType::L1};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
    }
}

TEST_F(UnitMeshMultiCQMultiDeviceBufferFixture, TestNon32BAlignedPageSizeForL1) {
    for (const auto& mesh_device : devices_) {
        log_info(tt::LogTest, "Running On Device {}", mesh_device->get_device_ids()[0]);
        TestBufferConfig config = {.num_pages = 1250, .page_size = 200, .buftype = BufferType::L1};

        distributed::MeshCommandQueue& a = mesh_device->mesh_command_queue(0);
        distributed::MeshCommandQueue& b = mesh_device->mesh_command_queue(1);
        vector<std::reference_wrapper<distributed::MeshCommandQueue>> cqs = {a, b};
        EXPECT_TRUE(
            local_test_functions::test_EnqueueWriteBuffer_and_EnqueueReadBuffer_multi_queue(mesh_device, cqs, config));
    }
}

}  // end namespace l1_tests

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, TestNonblockingReads) {
    constexpr BufferType buff_type = BufferType::L1;

    for (const auto& mesh_device : devices_) {
        distributed::DeviceLocalBufferConfig l1_config1{
            .page_size = 2048, .buffer_type = buff_type, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config1{.size = 2048};
        auto bufa = distributed::MeshBuffer::create(buffer_config1, l1_config1, mesh_device.get());
        auto src_a = local_test_functions::generate_arange_vector(bufa->size());
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), bufa, src_a, distributed::MeshCoordinate(0, 0), false);

        distributed::DeviceLocalBufferConfig l1_config2{
            .page_size = 2048, .buffer_type = buff_type, .bottom_up = false};
        const distributed::ReplicatedBufferConfig buffer_config2{.size = 2048};
        auto bufb = distributed::MeshBuffer::create(buffer_config2, l1_config2, mesh_device.get());

        auto src_b = local_test_functions::generate_arange_vector(bufb->size());
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), bufb, src_b, distributed::MeshCoordinate(0, 0), false);

        vector<uint32_t> result_a(bufa->size() / sizeof(uint32_t));
        distributed::ReadShard(mesh_device->mesh_command_queue(0), result_a, bufa, distributed::MeshCoordinate(0, 0));

        vector<uint32_t> result_b(bufb->size() / sizeof(uint32_t));
        distributed::ReadShard(mesh_device->mesh_command_queue(0), result_b, bufb, distributed::MeshCoordinate(0, 0));
        distributed::Finish(mesh_device->mesh_command_queue(0));

        EXPECT_EQ(src_a, result_a);
        EXPECT_EQ(src_b, result_b);
    }
}

TEST_F(UnitMeshCQSingleCardBufferFixture, EnqueueBufferVariousDims) {
    // Release fixture devices to use different mesh device dimensions
    devices_.clear();
    reserved_devices_.clear();

    for (const distributed::MeshShape& mesh_shape : {distributed::MeshShape(1, 1), distributed::MeshShape(1)}) {
        auto mesh_device = distributed::MeshDevice::create(distributed::MeshDeviceConfig(mesh_shape));

        for (const BufferType buftype : {BufferType::DRAM, BufferType::L1}) {
            constexpr uint32_t page_size = 2048;
            constexpr uint32_t num_pages = 8;
            constexpr uint32_t buf_size = num_pages * page_size;

            distributed::DeviceLocalBufferConfig local_config{
                .page_size = page_size, .buffer_type = buftype, .bottom_up = false};
            const distributed::ReplicatedBufferConfig buffer_config{.size = buf_size};

            auto buf = distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
            auto src = local_test_functions::generate_arange_vector(buf->size());

            EXPECT_NO_THROW(distributed::EnqueueWriteMeshBuffer(mesh_device->mesh_command_queue(0), buf, src, false));

            std::vector<uint32_t> dst;
            EXPECT_NO_THROW(distributed::EnqueueReadMeshBuffer(mesh_device->mesh_command_queue(0), dst, buf, true));

            EXPECT_EQ(src, dst);
        }

        mesh_device->close();
        mesh_device.reset();
    }
}

}  // end namespace basic_tests

namespace stress_tests {

// TODO: Add stress test that vary page size

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, WritesToRandomBufferTypeAndThenReadsBlocking) {
    BufferStressTestConfig config = {
        .seed = 0, .num_pages_total = 50000, .page_size = 2048, .max_num_pages_per_buffer = 16};

    for (const auto& mesh_device : devices_) {
        EXPECT_TRUE(local_test_functions::stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer<true>(
            mesh_device, mesh_device->mesh_command_queue(0), config));
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, WritesToRandomBufferTypeAndThenReadsNonblocking) {
    BufferStressTestConfig config = {
        .seed = 0, .num_pages_total = 50000, .page_size = 2048, .max_num_pages_per_buffer = 16};

    for (const auto& mesh_device : devices_) {
        if (not mesh_device->impl().get_devices()[0]->is_mmio_capable()) {
            continue;
        }
        EXPECT_TRUE(local_test_functions::stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer<true>(
            mesh_device, mesh_device->mesh_command_queue(0), config));
    }
}

// TODO: Split this into separate tests
TEST_F(UnitMeshCQSingleCardSharedBufferFixture, ShardedBufferL1ReadWrites) {
    std::map<std::string, std::vector<std::array<uint32_t, 2>>> test_params;

    for (const auto& mesh_device : devices_) {
        test_params = {
            {"cores",
             {{1, 1},
              {5, 1},
              {1, 5},
              {5, 3},
              {3, 5},
              {5, 5},
              {static_cast<uint32_t>(mesh_device->compute_with_storage_grid_size().x),
               static_cast<uint32_t>(mesh_device->compute_with_storage_grid_size().y)}}},
            {"num_pages", {{1, 1}, {2, 1}, {1, 2}, {2, 2}, {7, 11}, {3, 65}, {67, 4}, {3, 137}}},
            {"page_shape", {{32, 32}, {1, 4}, {1, 120}, {1, 1024}, {1, 2048}}}};
        const CoreCoord compute_grid_size = mesh_device->compute_with_storage_grid_size();
        for (const std::array<uint32_t, 2> cores : test_params.at("cores")) {
            if (cores[0] > compute_grid_size.x || cores[1] > compute_grid_size.y) {
                continue;
            }
            for (const std::array<uint32_t, 2> num_pages : test_params.at("num_pages")) {
                for (const std::array<uint32_t, 2> page_shape : test_params.at("page_shape")) {
                    for (const TensorMemoryLayout shard_strategy :
                         {TensorMemoryLayout::HEIGHT_SHARDED,
                          TensorMemoryLayout::WIDTH_SHARDED,
                          TensorMemoryLayout::BLOCK_SHARDED}) {
                        for (const uint32_t num_iterations : {
                                 1,
                             }) {
                            BufferStressTestConfigSharded config(num_pages, cores);
                            config.seed = 0;
                            config.num_iterations = num_iterations;
                            config.mem_config = shard_strategy;
                            config.page_shape = page_shape;
                            if (config.num_pages() > local_test_functions::max_interleaved_pages(
                                                         *mesh_device, BufferType::L1, config.page_size())) {
                                continue;
                            }
                            log_info(
                                tt::LogTest,
                                "Device: {} cores: [{},{}] num_pages: [{},{}] page_shape: [{},{}], shard_strategy: {}, "
                                "num_iterations: {}",
                                mesh_device->id(),
                                cores[0],
                                cores[1],
                                num_pages[0],
                                num_pages[1],
                                page_shape[0],
                                page_shape[1],
                                enchantum::to_string(shard_strategy).data(),
                                num_iterations);
                            local_test_functions::stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer_sharded(
                                mesh_device, mesh_device->mesh_command_queue(0), config, BufferType::L1, false);
                        }
                    }
                }
            }
        }
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, ShardedBufferDRAMReadWrites) {
    for (const auto& mesh_device : devices_) {
        for (const std::array<uint32_t, 2> cores :
             {std::array<uint32_t, 2>{1, 1},
              std::array<uint32_t, 2>{5, 1},
              std::array<uint32_t, 2>{
                  static_cast<uint32_t>(mesh_device->dram_grid_size().x),
                  static_cast<uint32_t>(mesh_device->dram_grid_size().y)}}) {
            for (const std::array<uint32_t, 2> num_pages : {
                     std::array<uint32_t, 2>{1, 1},
                     std::array<uint32_t, 2>{2, 1},
                     std::array<uint32_t, 2>{1, 2},
                     std::array<uint32_t, 2>{2, 2},
                     std::array<uint32_t, 2>{7, 11},
                     std::array<uint32_t, 2>{3, 65},
                     std::array<uint32_t, 2>{67, 4},
                     std::array<uint32_t, 2>{3, 137},
                 }) {
                for (const std::array<uint32_t, 2> page_shape : {
                         std::array<uint32_t, 2>{32, 32},
                         std::array<uint32_t, 2>{1, 4},
                         std::array<uint32_t, 2>{1, 120},
                         std::array<uint32_t, 2>{1, 1024},
                         std::array<uint32_t, 2>{1, 2048},
                     }) {
                    for (const TensorMemoryLayout shard_strategy :
                         {TensorMemoryLayout::HEIGHT_SHARDED,
                          TensorMemoryLayout::WIDTH_SHARDED,
                          TensorMemoryLayout::BLOCK_SHARDED}) {
                        for (const uint32_t num_iterations : {
                                 1,
                             }) {
                            BufferStressTestConfigSharded config(num_pages, cores);
                            config.seed = 0;
                            config.num_iterations = num_iterations;
                            config.mem_config = shard_strategy;
                            config.page_shape = page_shape;
                            log_info(
                                tt::LogTest,
                                "Device: {} cores: [{},{}] num_pages: [{},{}] page_shape: [{},{}], shard_strategy: "
                                "{}, num_iterations: {}",
                                mesh_device->id(),
                                cores[0],
                                cores[1],
                                num_pages[0],
                                num_pages[1],
                                page_shape[0],
                                page_shape[1],
                                enchantum::to_string(shard_strategy).data(),
                                num_iterations);
                            local_test_functions::stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer_sharded(
                                mesh_device, mesh_device->mesh_command_queue(0), config, BufferType::DRAM, false);
                        }
                    }
                }
            }
        }
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, ShardedBufferLargeL1ReadWrites) {
    for (const auto& mesh_device : devices_) {
        for (const std::array<uint32_t, 2> cores : {std::array<uint32_t, 2>{1, 1}, std::array<uint32_t, 2>{2, 3}}) {
            for (const std::array<uint32_t, 2> num_pages : {
                     std::array<uint32_t, 2>{1, 1},
                     std::array<uint32_t, 2>{1, 2},
                     std::array<uint32_t, 2>{2, 3},
                 }) {
                for (const std::array<uint32_t, 2> page_shape : {
                         std::array<uint32_t, 2>{1, 65536},
                         std::array<uint32_t, 2>{1, 65540},
                         std::array<uint32_t, 2>{1, 65568},
                         std::array<uint32_t, 2>{1, 65520},
                         std::array<uint32_t, 2>{1, 132896},
                         std::array<uint32_t, 2>{256, 256},
                         std::array<uint32_t, 2>{336, 272},
                     }) {
                    for (const TensorMemoryLayout shard_strategy :
                         {TensorMemoryLayout::HEIGHT_SHARDED,
                          TensorMemoryLayout::WIDTH_SHARDED,
                          TensorMemoryLayout::BLOCK_SHARDED}) {
                        for (const uint32_t num_iterations : {
                                 1,
                             }) {
                            BufferStressTestConfigSharded config(num_pages, cores);
                            config.seed = 0;
                            config.num_iterations = num_iterations;
                            config.mem_config = shard_strategy;
                            config.page_shape = page_shape;
                            if (config.num_pages() > local_test_functions::max_interleaved_pages(
                                                         *mesh_device, BufferType::L1, config.page_size())) {
                                continue;
                            }
                            log_info(
                                tt::LogTest,
                                "Device: {} cores: [{},{}] num_pages: [{},{}] page_shape: [{},{}], shard_strategy: {}, "
                                "num_iterations: {}",
                                mesh_device->id(),
                                cores[0],
                                cores[1],
                                num_pages[0],
                                num_pages[1],
                                page_shape[0],
                                page_shape[1],
                                enchantum::to_string(shard_strategy).data(),
                                num_iterations);
                            local_test_functions::stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer_sharded(
                                mesh_device, mesh_device->mesh_command_queue(0), config, BufferType::L1, true);
                        }
                    }
                }
            }
        }
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, ShardedBufferLargeDRAMReadWrites) {
    for (const auto& mesh_device : devices_) {
        for (const std::array<uint32_t, 2> cores : {std::array<uint32_t, 2>{1, 1}, std::array<uint32_t, 2>{6, 1}}) {
            for (const std::array<uint32_t, 2> num_pages : {
                     std::array<uint32_t, 2>{1, 1},
                     std::array<uint32_t, 2>{1, 2},
                     std::array<uint32_t, 2>{2, 3},
                 }) {
                for (const std::array<uint32_t, 2> page_shape : {
                         std::array<uint32_t, 2>{1, 65536},
                         std::array<uint32_t, 2>{1, 65540},
                         std::array<uint32_t, 2>{1, 65568},
                         std::array<uint32_t, 2>{1, 65520},
                         std::array<uint32_t, 2>{1, 132896},
                         std::array<uint32_t, 2>{256, 256},
                         std::array<uint32_t, 2>{336, 272},
                     }) {
                    for (const TensorMemoryLayout shard_strategy :
                         {TensorMemoryLayout::HEIGHT_SHARDED,
                          TensorMemoryLayout::WIDTH_SHARDED,
                          TensorMemoryLayout::BLOCK_SHARDED}) {
                        for (const uint32_t num_iterations : {
                                 1,
                             }) {
                            BufferStressTestConfigSharded config(num_pages, cores);
                            config.seed = 0;
                            config.num_iterations = num_iterations;
                            config.mem_config = shard_strategy;
                            config.page_shape = page_shape;
                            log_info(
                                tt::LogTest,
                                "Device: {} cores: [{},{}] num_pages: [{},{}] page_shape: [{},{}], shard_strategy: "
                                "{}, num_iterations: {}",
                                mesh_device->id(),
                                cores[0],
                                cores[1],
                                num_pages[0],
                                num_pages[1],
                                page_shape[0],
                                page_shape[1],
                                enchantum::to_string(shard_strategy).data(),
                                num_iterations);
                            local_test_functions::stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer_sharded(
                                mesh_device, mesh_device->mesh_command_queue(0), config, BufferType::DRAM, true);
                        }
                    }
                }
            }
        }
    }
}

TEST_F(UnitMeshCQSingleCardSharedBufferFixture, StressWrapTest) {
    if (this->arch_ == tt::ARCH::WORMHOLE_B0) {
        log_info(tt::LogTest, "cannot run this test on WH B0");
        GTEST_SKIP();
        return;  // skip for WH B0
    }

    // 10000 writes of ~4 MB wrap a 768 MB hugepage issue queue ~50 times; a smaller issue queue (e.g. a 12 MB
    // DRAM-backed one) stops at 64 wraps instead of thousands.
    BufferStressTestConfig config = {
        .page_size = 4096,
        .max_num_pages_per_buffer = 2000,
        .num_iterations = 10000,
        .num_issue_queue_wraps = 64,
        .num_unique_vectors = 20};
    for (const auto& mesh_device : devices_) {
        EXPECT_TRUE(local_test_functions::stress_test_EnqueueWriteBuffer_and_EnqueueReadBuffer_wrap(
            mesh_device, mesh_device->mesh_command_queue(0), config));
    }
}

}  // end namespace stress_tests

}  // namespace tt::tt_metal
