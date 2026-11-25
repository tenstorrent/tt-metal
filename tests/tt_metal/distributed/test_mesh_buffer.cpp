// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include "gmock/gmock.h"
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <tt-metalium/execution/distributed.hpp>
#include <array>
#include <cstddef>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <internal/mesh_device.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "common/env_lib.hpp"
#include "hostdevcommon/common_values.hpp"
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/experimental/core_subset_write/mesh_command_queue.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/forge_backdoor/global_semaphore.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/vocabulary/shape2d.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/experimental/shard_data_transfer.hpp>
#include <tt-metalium/memory/utils/memory_pin.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include "tests/tt_metal/tt_metal/common/host_transfer_stats_scope.hpp"
#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include "impl/context/metal_context.hpp"
#include "tt_metal/distributed/pinned_memory_cache.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/distributed/mesh_event_impl.hpp"
#include "tt_metal/impl/dispatch/host_cq.hpp"
#include "tt_metal/impl/dispatch/vector_aligned.hpp"

namespace tt::tt_metal::distributed::test {
namespace {

static_assert(!std::is_copy_constructible_v<MeshBuffer>, "MeshBuffer should not be copy constructible");
static_assert(!std::is_copy_assignable_v<MeshBuffer>, "MeshBuffer should not be copy assignable");
static_assert(std::is_move_constructible_v<MeshBuffer>, "MeshBuffer should be move constructible");
static_assert(std::is_move_assignable_v<MeshBuffer>, "MeshBuffer should be move assignable");

using MeshBufferTest2x4 = MeshDevice2x4Fixture;
using MeshBufferTest1x2 = MeshDevice1x2Fixture;
using MeshBufferTestSuite = GenericMeshDeviceFixture;
using MeshBufferViewTest = MeshDevice1x1Fixture;

// Runs only under slow dispatch, which the other mesh device suites skip on hardware.
class SlowDispatchMeshBufferTest : public MeshDeviceFixtureBase {
protected:
    SlowDispatchMeshBufferTest() :
        MeshDeviceFixtureBase(Config{.mesh_shape = MeshShape{1, 1}, .allow_slow_dispatch = true}) {}

    void SetUp() override {
        if (getenv("TT_METAL_SLOW_DISPATCH_MODE") == nullptr) {
            GTEST_SKIP() << "Covers the slow dispatch write path";
        }
        MeshDeviceFixtureBase::SetUp();
    }
};

class MeshBufferViewBoundsTest : public MeshDeviceFixtureBase {
protected:
    // Reserve small SRAM and reduce worker capacity to exercise both allocator boundaries.
    MeshBufferViewBoundsTest() :
        MeshDeviceFixtureBase(
            Config{.mesh_shape = MeshShape{1, 1}, .l1_small_size = 32 * 1024, .worker_l1_size = 512 * 1024}) {}
};

class MeshBufferTest1x2MultiCQ : public MeshDeviceFixtureBase {
protected:
    MeshBufferTest1x2MultiCQ() : MeshDeviceFixtureBase(Config{.mesh_shape = MeshShape{1, 2}, .num_cqs = 2}) {}
};

class ScopedPinnedMemoryCacheLimit {
public:
    explicit ScopedPinnedMemoryCacheLimit(size_t limit_bytes) :
        previous_limit_bytes_(
            tt::tt_metal::MetalContext::instance().rtoptions().get_pinned_memory_cache_limit_bytes()) {
        tt::tt_metal::MetalContext::instance().rtoptions().set_pinned_memory_cache_limit_bytes(limit_bytes);
    }

    ~ScopedPinnedMemoryCacheLimit() {
        tt::tt_metal::MetalContext::instance().rtoptions().set_pinned_memory_cache_limit_bytes(previous_limit_bytes_);
    }

private:
    size_t previous_limit_bytes_;
};

// Tells a transfer's copy path from its pinned path by how many bytes pass through a device's command queue. The copy
// path moves the payload through the queue: a write puts it in the issue queue during the enqueue call, and a read
// returns it through the completion queue. The pinned path has the device access the host memory directly, so only
// commands and events pass through. (PinnedMemory::lock_may_block() can't tell the paths apart: it is false once the
// transfer has completed.) The counts are taken modulo the queue size, so they only distinguish payloads smaller than
// the queue.
class CommandQueueTraffic {
public:
    CommandQueueTraffic(MeshDevice& mesh_device, const MeshCoordinate& coord, const MeshCommandQueue& cq) :
        hcq_(host_cq(*mesh_device.impl().get_device(coord), static_cast<uint8_t>(cq.id()))),
        issue_wr_ptr_(hcq_.issue_queue_write_ptr()),
        completion_rd_ptr_(hcq_.completion_queue_read_ptr()) {}

    // Bytes the host has written to the issue queue since construction.
    uint32_t issue_bytes() const {
        const uint32_t size = hcq_.issue_queue_size();
        return (hcq_.issue_queue_write_ptr() + size - issue_wr_ptr_) % size;
    }

    // Bytes the host has popped from the completion queue since construction. Call it after the read has completed.
    uint32_t completion_bytes() const {
        const uint32_t size = hcq_.completion_queue_size();
        return (hcq_.completion_queue_read_ptr() + size - completion_rd_ptr_) % size;
    }

private:
    const HostCq& hcq_;
    uint32_t issue_wr_ptr_;
    uint32_t completion_rd_ptr_;
};

struct DeviceLocalShardedBufferTestConfig {
    Shape2D num_pages_per_core;
    Shape2D num_cores;
    Shape2D page_shape;
    uint32_t element_size = 1;
    TensorMemoryLayout mem_config = TensorMemoryLayout::HEIGHT_SHARDED;
    ShardOrientation shard_orientation = ShardOrientation::ROW_MAJOR;

    Shape2D tensor2d_shape_in_pages() const {
        return {num_pages_per_core.height() * num_cores.height(), num_pages_per_core.width() * num_cores.width()};
    }

    uint32_t num_pages() const { return tensor2d_shape_in_pages().height() * tensor2d_shape_in_pages().width(); }

    std::array<uint32_t, 2> shard_shape() const {
        return {num_pages_per_core.height() * page_shape.height(), num_pages_per_core.width() * page_shape.width()};
    }

    CoreRangeSet shard_grid() const {
        return CoreRangeSet(std::set<CoreRange>(
            {CoreRange(CoreCoord(0, 0), CoreCoord(this->num_cores.height() - 1, this->num_cores.width() - 1))}));
    }

    uint32_t page_size() const { return page_shape.height() * page_shape.width() * element_size; }

    ShardSpecBuffer shard_parameters() const {
        return ShardSpecBuffer(
            this->shard_grid(),
            this->shard_shape(),
            this->shard_orientation,
            this->page_shape,
            this->tensor2d_shape_in_pages());
    }
};

std::vector<uint32_t> expected_shard_host_layout_after_filtered_write(
    Buffer& shard_buffer,
    uint32_t page_size_bytes,
    uint32_t sentinel_value,
    uint32_t new_value,
    const CoreRangeSet& filter) {
    const auto mapping = shard_buffer.get_buffer_page_mapping();
    const uint32_t words_per_page = page_size_bytes / sizeof(uint32_t);
    const uint32_t num_u32 = static_cast<uint32_t>(shard_buffer.size() / sizeof(uint32_t));
    std::vector<uint32_t> expected(num_u32, sentinel_value);
    for (auto it = mapping->begin(); it != mapping->end(); ++it) {
        const auto mp = *it;
        const CoreCoord& core = mapping->all_cores.at(mp.core_id);
        const uint32_t v = (filter.empty() || !filter.contains(core)) ? sentinel_value : new_value;
        const size_t base = static_cast<size_t>(mp.host_page) * words_per_page;
        std::fill(expected.begin() + base, expected.begin() + base + words_per_page, v);
    }
    return expected;
}

// Reject incomplete, inconsistent and invalid addresses through the Metal API itself.
TEST_F(MeshBufferViewTest, RejectsInvalidPlacements) {
    using namespace tt::tt_metal::experimental::per_core_allocation;
    // Leave room for unequal addresses so that case tests equality rather than SRAM bounds.
    DeviceLocalShardedBufferTestConfig config{
        .num_pages_per_core = {1, 3}, .num_cores = {2, 1}, .page_shape = {1, 256}};
    const DeviceLocalBufferConfig local{
        .page_size = config.page_size(),
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(config.shard_parameters(), config.mem_config)};
    const ReplicatedBufferConfig replicated{.size = config.num_pages() * config.page_size()};
    auto owner = MeshBuffer::create(replicated, local, mesh_device_.get());
    const TensorSpec spec(
        Shape{2, 64},
        TensorLayout(
            DataType::UINT32,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig(
                TensorMemoryLayout::HEIGHT_SHARDED,
                BufferType::L1,
                ShardSpec(config.shard_grid(), {1, 64}, ShardOrientation::ROW_MAJOR))));
    const DeviceAddr address = owner->address();
    const MeshCoordinate coord(0, 0);
    PerNodeMeshDeviceMemorySpan valid;
    valid.per_device_spans[coord].per_node_spans = {
        {CoreCoord(0, 0), {address, 256}}, {CoreCoord(1, 0), {address, 256}}};
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    EXPECT_EQ(create_sram_buffer_view(*mesh_device_, spec, valid).address(), address);
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, {}); },
        ThrowsMessage<std::runtime_error>(HasSubstr("requires addresses")));
    auto invalid = valid;
    invalid.per_device_spans.at(coord).per_node_spans.erase(CoreCoord(1, 0));
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, invalid); },
        ThrowsMessage<std::runtime_error>(HasSubstr("must cover every configured data core")));
    invalid = valid;
    invalid.per_device_spans.at(coord).per_node_spans.emplace(CoreCoord(2, 0), NodeLocalSpan{address, 256});
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, invalid); },
        ThrowsMessage<std::runtime_error>(HasSubstr("core is not in the buffer configuration")));
    invalid = valid;
    invalid.per_device_spans.at(coord).per_node_spans.at(CoreCoord(1, 0)).address += 1;
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, invalid); },
        ThrowsMessage<std::runtime_error>(HasSubstr("address must be aligned")));
    invalid.per_device_spans.at(coord).per_node_spans.at(CoreCoord(1, 0)).address = address + 256;
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, invalid); },
        ThrowsMessage<std::runtime_error>(HasSubstr("requires one address on every core")));
    invalid = valid;
    invalid.per_device_spans.emplace(MeshCoordinate(0, 1), valid.per_device_spans.at(coord));
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, invalid); },
        ThrowsMessage<std::runtime_error>(HasSubstr("device coordinate is outside the mesh")));
    invalid = valid;
    for (auto& [core, span] : invalid.per_device_spans.at(coord).per_node_spans) {
        span.address = tt::tt_metal::internal::get_device(*mesh_device_, coord)->l1_size_per_core();
    }
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, invalid); },
        ThrowsMessage<std::runtime_error>(HasSubstr("outside allocatable L1")));
    invalid = valid;
    invalid.per_device_spans.at(coord).per_node_spans.at(CoreCoord(0, 0)).address = 0;
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, invalid); },
        ThrowsMessage<std::runtime_error>(HasSubstr("outside allocatable L1")));
    invalid = valid;
    invalid.per_device_spans.at(coord).per_node_spans.at(CoreCoord(0, 0)).size = 255;
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, invalid); },
        ThrowsMessage<std::runtime_error>(HasSubstr("padded tensor footprint exceeds supplied span")));
    invalid = valid;
    invalid.per_device_spans.at(coord).per_node_spans.at(CoreCoord(0, 0)).size = std::numeric_limits<uint64_t>::max();
    EXPECT_THAT(
        [&] { create_sram_buffer_view(*mesh_device_, spec, invalid); },
        ThrowsMessage<std::runtime_error>(HasSubstr("outside allocatable L1")));
}

// Ordinary views and semaphores must not cross into reserved small SRAM, even when physically in bounds.
TEST_F(MeshBufferViewBoundsTest, RespectsAllocatorRegions) {
    using namespace tt::tt_metal::experimental::per_core_allocation;
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    const MeshCoordinate coord(0, 0);
    auto* device = tt::tt_metal::internal::get_device(*mesh_device_, coord);
    const auto& allocator = device->allocator();
    const DeviceAddr base = allocator->get_base_allocator_addr(HalMemType::L1);
    const DeviceAddr end = base + allocator->get_bank_size(BufferType::L1);
    const DeviceAddr alignment = allocator->get_alignment(BufferType::L1);
    ASSERT_EQ(device->l1_size_per_core() - end, 32 * 1024);
    ASSERT_GE(base, device->l1_size_per_core() - 512 * 1024);
    DeviceLocalShardedBufferTestConfig config{
        .num_pages_per_core = {1, 1}, .num_cores = {1, 1}, .page_shape = {1, 256}};
    const TensorSpec spec(
        Shape{1, 64},
        TensorLayout(
            DataType::UINT32,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig(
                TensorMemoryLayout::HEIGHT_SHARDED,
                BufferType::L1,
                ShardSpec(config.shard_grid(), {1, 64}, ShardOrientation::ROW_MAJOR))));
    const auto footprint = spec.compute_consumed_memory_bytes_per_bank(alignment, 1);
    // Describe the supplied bytes without claiming ownership or writing them.
    const auto memory_at = [&](DeviceAddr address) {
        PerNodeMeshDeviceMemorySpan memory;
        memory.per_device_spans[coord].per_node_spans.emplace(CoreCoord(0, 0), NodeLocalSpan{address, footprint});
        return memory;
    };
    // Boundary views carry metadata only; no writes occur without an owning allocation.
    for (const DeviceAddr address : {base, end - footprint}) {
        EXPECT_EQ(create_sram_buffer_view(*mesh_device_, spec, memory_at(address)).address(), address);
    }
    for (const DeviceAddr address : {base - alignment, end - alignment, end, end + 16 * 1024}) {
        EXPECT_THAT(
            [&] { create_sram_buffer_view(*mesh_device_, spec, memory_at(address)); },
            ThrowsMessage<std::runtime_error>(HasSubstr("outside allocatable L1")));
    }
    const DeviceLocalBufferConfig small_config{
        .page_size = config.page_size(),
        .buffer_type = BufferType::L1_SMALL,
        .sharding_args = BufferShardingArgs(config.shard_parameters(), config.mem_config)};
    auto small_owner = MeshBuffer::create(
        ReplicatedBufferConfig{.size = config.num_pages() * config.page_size()}, small_config, mesh_device_.get());
    std::vector<uint32_t> expected(64, 91);
    WriteShard(mesh_device_->mesh_command_queue(0), small_owner, expected, coord, true);
    EXPECT_THAT(
        [&] {
            tt::tt_metal::experimental::CreateGlobalSemaphore(
                *mesh_device_, config.shard_grid(), 37, BufferType::L1, small_owner->address());
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("outside allocatable L1")));
    for (const DeviceAddr address : {end - alignment, DeviceAddr{device->l1_size_per_core()}}) {
        EXPECT_THAT(
            [&] {
                tt::tt_metal::experimental::CreateGlobalSemaphore(
                    *mesh_device_, config.shard_grid(), 37, BufferType::L1_SMALL, address);
            },
            ThrowsMessage<std::runtime_error>(HasSubstr("outside allocatable L1")));
    }
    std::vector<uint32_t> readback;
    ReadShard(mesh_device_->mesh_command_queue(0), readback, small_owner, coord);
    EXPECT_EQ(readback, expected);
    {
        auto semaphore = tt::tt_metal::experimental::CreateGlobalSemaphore(
            *mesh_device_, config.shard_grid(), 37, BufferType::L1_SMALL, small_owner->address());
        EXPECT_EQ(semaphore.address(), small_owner->address());
    }
    ReadShard(mesh_device_->mesh_command_queue(0), readback, small_owner, coord);
    ASSERT_EQ(readback.size(), expected.size());
    EXPECT_EQ(readback.front(), 37);
    // Padding within the written word's alignment block is unspecified; neighboring blocks stay intact.
    EXPECT_TRUE(std::equal(
        readback.begin() + alignment / sizeof(uint32_t),
        readback.end(),
        expected.begin() + alignment / sizeof(uint32_t)));
    // A null initializer checks the final valid word without writing unowned memory.
    EXPECT_EQ(
        tt::tt_metal::experimental::CreateGlobalSemaphore(
            *mesh_device_, config.shard_grid(), std::nullopt, BufferType::L1, end - alignment)
            .address(),
        end - alignment);
}

// Different per-core addresses must survive transfers and view destruction without touching neighbors.
TEST_F(MeshBufferViewTest, DistinctCoreAddressesPreserveBacking) {
    using namespace tt::tt_metal::experimental::per_core_allocation;
    DeviceLocalShardedBufferTestConfig config{
        .num_pages_per_core = {1, 3}, .num_cores = {2, 1}, .page_shape = {1, 256}};
    DeviceLocalBufferConfig local{
        .page_size = config.page_size(),
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(config.shard_parameters(), config.mem_config)};
    auto owner = MeshBuffer::create(
        ReplicatedBufferConfig{.size = config.num_pages() * config.page_size()}, local, mesh_device_.get());
    const MeshCoordinate coord(0, 0);
    std::vector<uint32_t> expected(384, 91);
    WriteShard(mesh_device_->mesh_command_queue(0), owner, expected, coord, true);
    config.num_pages_per_core = {1, 1};
    local.sharding_args = BufferShardingArgs(config.shard_parameters(), config.mem_config);
    set_per_core_allocation(local.sharding_args, true);
    MemoryConfig memory(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(config.shard_grid(), {1, 64}, ShardOrientation::ROW_MAJOR));
    set_per_core_allocation(memory, true);
    const TensorSpec spec(Shape{2, 64}, TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory));
    PerNodeMeshDeviceMemorySpan spans;
    spans.per_device_spans[coord].per_node_spans = {
        {CoreCoord(0, 0), {owner->address(), 256}}, {CoreCoord(1, 0), {owner->address() + 256, 256}}};
    // These legacy transfer helpers require shared ownership; the view factory itself does not.
    auto view = std::make_shared<MeshBuffer>(create_sram_buffer_view(*mesh_device_, spec, spans));
    std::vector<uint32_t> values(128, 17);
    std::fill(values.begin() + 64, values.end(), 29);
    WriteShard(mesh_device_->mesh_command_queue(0), view, values, coord, true);
    std::vector<uint32_t> readback;
    ReadShard(mesh_device_->mesh_command_queue(0), readback, view, coord);
    EXPECT_EQ(readback, values);
    std::fill(expected.begin(), expected.begin() + 64, 17);
    std::fill(expected.begin() + 256, expected.begin() + 320, 29);
    view.reset();
    ReadShard(mesh_device_->mesh_command_queue(0), readback, owner, coord);
    EXPECT_EQ(readback, expected);
}

TEST_F(MeshBufferTestSuite, CreateOnSingleDeviceSetsAddress) {
    constexpr DeviceAddr page_size = 1024;
    const DeviceLocalBufferConfig local{.page_size = page_size, .buffer_type = BufferType::L1};
    const MeshCoordinate coord = mesh_device_->get_view().get_local_mesh_coord_range().start_coord();
    auto mesh_buffer = experimental::per_core_allocation::create_on_single_device(
        ReplicatedBufferConfig{.size = 4 * page_size}, local, mesh_device_.get(), coord);
    const DeviceAddr device_address = mesh_buffer->get_device_buffer(coord)->address();
    EXPECT_NE(device_address, 0);
    EXPECT_EQ(mesh_buffer->address(), device_address);
}

TEST_F(MeshBufferTestSuite, PageQueriesMatchDeviceBuffer) {
    constexpr DeviceAddr page_size = 100;
    constexpr uint32_t num_pages = 5;
    const MeshCoordinate coord = mesh_device_->get_view().get_local_mesh_coord_range().start_coord();
    // 3 shards of 2 pages over 2 nodes: one node holds 2 shards, so the device takes 2 * 2 * 2 pages.
    const BufferDistributionSpec distribution_spec(
        Shape({num_pages, 1}), Shape({2, 1}), std::vector<NodeCoord>{NodeCoord(0, 0), NodeCoord(0, 1)});
    // ShardSpecBuffer holds one shard per node, so its 3 shards need 3 nodes: the device takes 3 * 2 pages.
    const ShardSpecBuffer shard_spec(
        NodeRangeSet(NodeRange(NodeCoord(0, 0), NodeCoord(0, 2))),
        {2, 1},
        ShardOrientation::ROW_MAJOR,
        {1, 1},
        {num_pages, 1});
    // The expected page counts catch a sharding fixture that can't hold the buffer: the device buffer reports the same
    // wrong count, so comparing with it alone wouldn't.
    struct Case {
        BufferType buffer_type;
        BufferShardingArgs sharding_args;
        uint32_t num_dev_pages;
    };
    const std::vector<Case> cases{
        {BufferType::DRAM, BufferShardingArgs(), num_pages},
        {BufferType::L1, BufferShardingArgs(), num_pages},
        {BufferType::L1, BufferShardingArgs(distribution_spec), 8},
        {BufferType::L1, BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED), 6},
    };
    for (const auto& [buffer_type, sharding_args, expected_num_dev_pages] : cases) {
        const DeviceLocalBufferConfig local{
            .page_size = page_size, .buffer_type = buffer_type, .sharding_args = sharding_args};
        auto mesh_buffer =
            MeshBuffer::create(ReplicatedBufferConfig{.size = num_pages * page_size}, local, mesh_device_.get());
        const Buffer* device_buffer = mesh_buffer->get_device_buffer(coord);
        EXPECT_EQ(mesh_buffer->alignment(), device_buffer->alignment());
        EXPECT_EQ(mesh_buffer->aligned_page_size(), device_buffer->aligned_page_size());
        EXPECT_EQ(mesh_buffer->num_dev_pages(), expected_num_dev_pages);
        EXPECT_EQ(mesh_buffer->num_dev_pages(), device_buffer->num_dev_pages());
        EXPECT_EQ(mesh_buffer->aligned_size(), device_buffer->aligned_size());
    }
}

TEST_F(MeshBufferTest2x4, ShardedBufferInitialization) {
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};

    const ShardedBufferConfig buffer_config{
        .global_size = 16 << 10, .global_buffer_shape = {64, 128}, .shard_shape = {32, 32}};
    EXPECT_EQ(buffer_config.compute_datum_size_bytes(), 2);
    auto sharded_buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());

    EXPECT_EQ(sharded_buffer->size(), 16 << 10);
    EXPECT_EQ(sharded_buffer->global_layout(), MeshBufferLayout::SHARDED);
    EXPECT_EQ(sharded_buffer->device_local_size(), 2 << 10);
    EXPECT_THAT(
        [&] { (void)sharded_buffer->replicated_config(); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("Can only query the replicated config for a replicated MeshBuffer")));
}

TEST_F(MeshBufferTest2x4, ReplicatedBufferInitialization) {
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};

    const ReplicatedBufferConfig buffer_config{.size = 16 << 10};
    auto replicated_buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());

    EXPECT_EQ(replicated_buffer->size(), 16 << 10);
    EXPECT_EQ(replicated_buffer->global_layout(), MeshBufferLayout::REPLICATED);
    EXPECT_EQ(replicated_buffer->device_local_size(), 16 << 10);
    EXPECT_EQ(replicated_buffer->replicated_config().size, 16 << 10);
}

TEST_F(MeshBufferTest2x4, CreateViewKeepsSourceConfig) {
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};

    auto replicated_buffer =
        MeshBuffer::create(ReplicatedBufferConfig{.size = 16 << 10}, device_local_config, mesh_device_.get());
    auto replicated_view = MeshBuffer::create_view(
        *replicated_buffer, device_local_config, mesh_device_.get(), replicated_buffer->address());
    EXPECT_EQ(replicated_view->address(), replicated_buffer->address());
    EXPECT_EQ(replicated_view->global_layout(), MeshBufferLayout::REPLICATED);
    EXPECT_EQ(replicated_view->replicated_config().size, 16 << 10);

    const ShardedBufferConfig sharded_config{
        .global_size = 16 << 10, .global_buffer_shape = {64, 128}, .shard_shape = {32, 32}};
    auto sharded_buffer = MeshBuffer::create(sharded_config, device_local_config, mesh_device_.get());
    auto sharded_view =
        MeshBuffer::create_view(*sharded_buffer, device_local_config, mesh_device_.get(), sharded_buffer->address());
    EXPECT_EQ(sharded_view->address(), sharded_buffer->address());
    EXPECT_EQ(sharded_view->global_layout(), MeshBufferLayout::SHARDED);
    EXPECT_EQ(sharded_view->size(), 16 << 10);
    EXPECT_EQ(sharded_view->device_local_size(), 2 << 10);
}

TEST_F(MeshBufferTestSuite, EnqueueWriteMeshBufferValidSrcSize) {
    constexpr size_t buffer_size = 16;

    const DeviceLocalBufferConfig device_local_config{
        .page_size = buffer_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
    const ReplicatedBufferConfig buffer_config{.size = buffer_size};
    auto mesh_buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());
    std::vector<uint8_t> small_src_vec(buffer_size / 2, 0);
    std::vector<uint8_t> exact_src_vec(buffer_size, 0);
    std::vector<uint8_t> large_src_vec(buffer_size * 2, 0);

    EXPECT_THROW(
        EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), mesh_buffer, small_src_vec), std::exception);
    EXPECT_NO_THROW(EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), mesh_buffer, exact_src_vec, true));
    EXPECT_NO_THROW(EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), mesh_buffer, large_src_vec, true));
}

TEST_F(MeshBufferTest2x4, Deallocation) {
    // Verify that a buffer is deallocated on the MeshDevice when it goes
    // out of scope on host. Create a buffer with a certain config in limited
    // scope. Record its address. Create another buffer with the same config
    // outside the scope. Verify that addresses match.
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};

    const ReplicatedBufferConfig buffer_config{.size = 16 << 10};

    // Fetch an address that the allocator provides on first allocation.
    const uint32_t expected_address = [&]() {
        auto buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());
        EXPECT_TRUE(buffer->is_allocated());
        return buffer->address();
    }();

    // Test that creating and deallocating a MeshBuffer frees the address.
    auto buffer1 = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());
    EXPECT_TRUE(buffer1->is_allocated());
    EXPECT_EQ(buffer1->address(), expected_address);

    buffer1->deallocate();
    EXPECT_FALSE(buffer1->is_allocated());

    auto buffer2 = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());
    EXPECT_TRUE(buffer2->is_allocated());
    EXPECT_EQ(buffer2->address(), expected_address);

    // Test deallocation of the view also works.
    auto buffer_view = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get(), buffer2->address());
    EXPECT_TRUE(buffer_view->is_allocated());
    EXPECT_EQ(buffer_view->address(), expected_address);

    buffer_view->deallocate();
    EXPECT_FALSE(buffer_view->is_allocated());
}

// Frees a MeshBuffer after its MeshDevice was closed and another MeshDevice opened the same chip. The free must not
// reach the new MeshDevice's devices, where it would release an address that a buffer of the new MeshDevice holds.
TEST(MeshBufferTest, DeallocationAfterMeshDeviceReopened) {
    const MeshDeviceConfig config(MeshShape(1, 1));
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 2048, .buffer_type = BufferType::DRAM, .bottom_up = false};
    const ReplicatedBufferConfig buffer_config{.size = 2048};

    auto closed_mesh_device =
        MeshDevice::create(config, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, DispatchCoreType::WORKER);
    auto stale = MeshBuffer::create(buffer_config, device_local_config, closed_mesh_device.get());
    closed_mesh_device->close();

    auto mesh_device =
        MeshDevice::create(config, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, DispatchCoreType::WORKER);
    auto held = MeshBuffer::create(buffer_config, device_local_config, mesh_device.get());
    // Its devices are closed, even though the chip is open again, so no device buffer can be built.
    EXPECT_THAT(
        [&] { (void)stale->get_device_buffer(MeshCoordinate(0, 0)); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("the MeshBuffer's devices are closed")));
    stale.reset();
    auto next = MeshBuffer::create(buffer_config, device_local_config, mesh_device.get());
    EXPECT_NE(next->address(), held->address());

    next.reset();
    held.reset();
    mesh_device->close();
}

// A MeshBuffer of a closed submesh serves no device buffers, even though the parent keeps the devices open: the close
// released its allocation, and a new submesh may since have allocated the same address.
TEST_F(MeshBufferTestSuite, ClosedSubmeshServesNoDeviceBuffers) {
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};
    const ReplicatedBufferConfig buffer_config{.size = 1024};

    auto closed_submesh = mesh_device_->create_submesh(MeshShape(1, 1));
    auto stale = MeshBuffer::create(buffer_config, device_local_config, closed_submesh.get());
    closed_submesh->close();

    auto submesh = mesh_device_->create_submesh(MeshShape(1, 1));
    auto live = MeshBuffer::create(buffer_config, device_local_config, submesh.get());
    EXPECT_THAT(
        [&] { (void)stale->get_device_buffer(MeshCoordinate(0, 0)); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("the MeshBuffer's MeshDevice is closed")));
    EXPECT_NE(live->get_device_buffer(MeshCoordinate(0, 0)), nullptr);
}

TEST(MeshBufferTest, DeallocationWithoutMeshDevice) {
    constexpr int iterations = 100;

    for (int i = 0; i < iterations; i++) {
        MeshDeviceConfig config(MeshShape(1, 1));
        auto mesh_device =
            MeshDevice::create(config, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, DispatchCoreType::WORKER);

        const DeviceLocalBufferConfig device_local_config{
            .page_size = 2048, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const ReplicatedBufferConfig buffer_config{.size = 2048};
        auto buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device.get());

        mesh_device.reset();
    }
}

TEST(MeshBufferTest, DeallocationWithMeshDeviceClosed) {
    constexpr int iterations = 100;

    for (int i = 0; i < iterations; i++) {
        MeshDeviceConfig config(MeshShape(1, 1));
        auto mesh_device =
            MeshDevice::create(config, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, DispatchCoreType::WORKER);

        const DeviceLocalBufferConfig device_local_config{
            .page_size = 2048, .buffer_type = BufferType::DRAM, .bottom_up = false};
        const ReplicatedBufferConfig buffer_config{.size = 2048};
        auto buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device.get());

        mesh_device->close();
    }
}

TEST(MeshBufferTest, GetDeviceBufferWithoutMeshDevice) {
    // A device buffer fetched before its MeshDevice is destroyed is not returned after it: its Device is gone.
    auto mesh_device = MeshDevice::create(
        MeshDeviceConfig(MeshShape(1, 1)),
        DEFAULT_L1_SMALL_SIZE,
        DEFAULT_TRACE_REGION_SIZE,
        1,
        DispatchCoreType::WORKER);
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 2048, .buffer_type = BufferType::DRAM, .bottom_up = false};
    auto buffer = MeshBuffer::create(ReplicatedBufferConfig{.size = 2048}, device_local_config, mesh_device.get());
    const MeshCoordinate coord(0, 0);
    EXPECT_NE(buffer->get_device_buffer(coord), nullptr);

    mesh_device.reset();
    EXPECT_ANY_THROW(buffer->get_device_buffer(coord));
}

TEST(MeshBufferTest, GetDeviceBufferAfterCloseWithTwoDevices) {
    // Fetching another entry after the close does not make the one fetched before it trusted again.
    if (tt::tt_metal::GetNumAvailableDevices() < 2) {
        GTEST_SKIP() << "Needs two devices";
    }
    auto mesh_device = MeshDevice::create(
        MeshDeviceConfig(MeshShape(1, 2)),
        DEFAULT_L1_SMALL_SIZE,
        DEFAULT_TRACE_REGION_SIZE,
        1,
        DispatchCoreType::WORKER);
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 2048, .buffer_type = BufferType::DRAM, .bottom_up = false};
    auto buffer = MeshBuffer::create(ReplicatedBufferConfig{.size = 2048}, device_local_config, mesh_device.get());
    const MeshCoordinate fetched(0, 1);
    const MeshCoordinate other(0, 0);
    EXPECT_NE(buffer->get_device_buffer(fetched), nullptr);

    mesh_device.reset();
    EXPECT_ANY_THROW(buffer->get_device_buffer(other));
    EXPECT_ANY_THROW(buffer->get_device_buffer(fetched));
}

TEST_F(MeshBufferTest2x4, GetDeviceBuffer) {
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};

    auto replicated_buffer =
        MeshBuffer::create(ReplicatedBufferConfig{.size = 16 << 10}, device_local_config, mesh_device_.get());

    // Out of bounds coordinates.
    EXPECT_ANY_THROW(replicated_buffer->get_device_buffer(MeshCoordinate{2, 4}));

    EXPECT_NO_THROW(replicated_buffer->get_device_buffer(MeshCoordinate{1, 3}));
}

TEST_F(MeshBufferTest2x4, GetDeviceBufferForEveryLocalDevice) {
    // Device buffers other than the reference one are built on first use; each must still be a buffer on its own
    // device at the lockstep address, and be built only once.
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};
    const ShardedBufferConfig buffer_config{
        .global_size = 16 << 10, .global_buffer_shape = {64, 128}, .shard_shape = {32, 32}};
    auto mesh_buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());
    // A view over the same address takes the externally-owned path.
    auto mesh_buffer_view =
        MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get(), mesh_buffer->address());

    for (const auto& buffer : {mesh_buffer, mesh_buffer_view}) {
        std::optional<MeshCoordinate> first_local_coord;
        for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
            if (!mesh_device_->is_local(coord)) {
                continue;
            }
            if (!first_local_coord.has_value()) {
                first_local_coord = coord;
            }
            Buffer* device_buffer = buffer->get_device_buffer(coord);
            ASSERT_NE(device_buffer, nullptr);
            EXPECT_EQ(device_buffer->device(), tt::tt_metal::internal::get_device(*mesh_device_, coord));
            EXPECT_EQ(device_buffer->address(), buffer->address());
            EXPECT_EQ(device_buffer->size(), buffer->device_local_size());
            EXPECT_EQ(device_buffer->page_size(), buffer->page_size());
            EXPECT_EQ(device_buffer->buffer_type(), BufferType::DRAM);
            EXPECT_EQ(buffer->get_device_buffer(coord), device_buffer);
        }
        ASSERT_TRUE(first_local_coord.has_value());
        EXPECT_EQ(buffer->get_reference_buffer(), buffer->get_device_buffer(*first_local_coord));
    }
}

// Local device coordinates in the order MeshBuffer visits them; the first one holds the reference buffer.
std::vector<MeshCoordinate> local_coords(const MeshDevice& mesh_device) {
    std::vector<MeshCoordinate> coords;
    for (const auto& coord : MeshCoordinateRange(mesh_device.shape())) {
        if (mesh_device.is_local(coord)) {
            coords.push_back(coord);
        }
    }
    return coords;
}

TEST_F(MeshBufferTest2x4, GetDeviceBufferConcurrentFirstUse) {
    // Threads racing on the first use of a device buffer must all get the same one.
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};
    const auto coords = local_coords(*mesh_device_);
    if (coords.size() < 2) {
        GTEST_SKIP() << "Needs two local devices";
    }
    // Not the first device, whose buffer is the reference one and is built at allocation.
    const MeshCoordinate& coord = coords[1];
    constexpr int kNumThreads = 8;
    // A fresh MeshBuffer per round, so that every round races on an entry that is not built yet.
    constexpr int kNumRounds = 20;

    for (int round = 0; round < kNumRounds; round++) {
        auto mesh_buffer =
            MeshBuffer::create(ReplicatedBufferConfig{.size = 16 << 10}, device_local_config, mesh_device_.get());
        std::vector<Buffer*> device_buffers(kNumThreads, nullptr);
        std::atomic<bool> start{false};
        std::vector<std::thread> threads;
        threads.reserve(kNumThreads);
        for (int i = 0; i < kNumThreads; i++) {
            threads.emplace_back([&, i]() {
                while (!start.load()) {
                    std::this_thread::yield();
                }
                // An exception escaping the thread would terminate the test binary.
                try {
                    device_buffers[i] = mesh_buffer->get_device_buffer(coord);
                } catch (const std::exception& e) {
                    ADD_FAILURE() << e.what();
                }
            });
        }
        start = true;
        for (auto& thread : threads) {
            thread.join();
        }

        ASSERT_NE(device_buffers[0], nullptr);
        for (auto* device_buffer : device_buffers) {
            EXPECT_EQ(device_buffer, device_buffers[0]);
        }
        EXPECT_EQ(device_buffers[0]->address(), mesh_buffer->address());
        EXPECT_EQ(mesh_buffer->get_device_buffer(coord), device_buffers[0]);
    }
}

TEST_F(MeshBufferTest2x4, GetDeviceBufferAfterDeallocate) {
    // After deallocate() the address may already belong to another buffer, so no device buffer is returned, whether it
    // was built before or not.
    const auto coords = local_coords(*mesh_device_);
    if (coords.size() < 2) {
        GTEST_SKIP() << "Needs two local devices";
    }
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};
    const ReplicatedBufferConfig buffer_config{.size = 16 << 10};
    auto used_buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());
    EXPECT_NE(used_buffer->get_device_buffer(coords[1]), nullptr);
    auto unused_buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());

    for (const auto& mesh_buffer : {used_buffer, unused_buffer}) {
        mesh_buffer->deallocate();
        EXPECT_FALSE(mesh_buffer->is_allocated());
        // The reference buffer and the second device's buffer.
        EXPECT_ANY_THROW(mesh_buffer->get_device_buffer(coords[0]));
        EXPECT_ANY_THROW(mesh_buffer->get_device_buffer(coords[1]));
    }
}

TEST_F(MeshBufferTestSuite, UniqueId) {
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};
    const ReplicatedBufferConfig buffer_config{.size = 16 << 10};
    auto owner = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());
    auto other = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());

    const auto owner_id = owner->unique_id();
    ASSERT_TRUE(owner_id.has_value());
    ASSERT_TRUE(other->unique_id().has_value());
    EXPECT_NE(*owner_id, *other->unique_id());

    // A MeshBuffer created at an explicit address doesn't own the allocation.
    auto view = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get(), owner->address());
    EXPECT_FALSE(view->unique_id().has_value());

    // The ID identifies the allocation for the MeshBuffer's lifetime, as Buffer::unique_id() does.
    owner->deallocate();
    EXPECT_EQ(owner->unique_id(), owner_id);
}

TEST_F(MeshBufferTestSuite, MoveConstructor) {
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};

    const ReplicatedBufferConfig buffer_config{.size = 16 << 10};
    auto original_buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());

    const auto original_address = original_buffer->address();
    const auto original_size = original_buffer->size();
    const auto original_device_local_size = original_buffer->device_local_size();

    EXPECT_TRUE(original_buffer->is_allocated());

    MeshBuffer moved_buffer(std::move(*original_buffer));

    EXPECT_TRUE(moved_buffer.is_allocated());
    EXPECT_EQ(moved_buffer.address(), original_address);
    EXPECT_EQ(moved_buffer.size(), original_size);
    EXPECT_EQ(moved_buffer.device_local_size(), original_device_local_size);

    EXPECT_FALSE(original_buffer->is_allocated());
}

TEST_F(MeshBufferTestSuite, MoveAssignment) {
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};

    const ReplicatedBufferConfig buffer_config{.size = 16 << 10};
    auto source_buffer = MeshBuffer::create(buffer_config, device_local_config, mesh_device_.get());

    const auto source_address = source_buffer->address();
    const auto source_size = source_buffer->size();
    const auto source_device_local_size = source_buffer->device_local_size();

    EXPECT_TRUE(source_buffer->is_allocated());

    const ReplicatedBufferConfig target_buffer_config{.size = 8 << 10};
    auto target_buffer = MeshBuffer::create(target_buffer_config, device_local_config, mesh_device_.get());
    const auto target_original_address = target_buffer->address();

    EXPECT_TRUE(target_buffer->is_allocated());
    EXPECT_NE(target_buffer->address(), source_address);

    *target_buffer = std::move(*source_buffer);

    EXPECT_TRUE(target_buffer->is_allocated());
    EXPECT_EQ(target_buffer->address(), source_address);
    EXPECT_EQ(target_buffer->size(), source_size);
    EXPECT_EQ(target_buffer->device_local_size(), source_device_local_size);

    EXPECT_FALSE(source_buffer->is_allocated());

    auto new_buffer = MeshBuffer::create(target_buffer_config, device_local_config, mesh_device_.get());
    EXPECT_EQ(new_buffer->address(), target_original_address);
}

class DeviceLocalMeshBufferShardingTest
    : public MeshBufferTest2x4,
      public testing::WithParamInterface<
          std::tuple<std::array<uint32_t, 2>, std::array<uint32_t, 2>, TensorMemoryLayout>> {};

TEST_P(DeviceLocalMeshBufferShardingTest, ShardingTest) {
    auto [num_pages_per_core, page_shape, shard_strategy] = GetParam();
    CoreCoord core_grid_size = mesh_device_->compute_with_storage_grid_size();

    DeviceLocalShardedBufferTestConfig test_config{
        .num_pages_per_core = num_pages_per_core,
        .num_cores = {core_grid_size.x, core_grid_size.y},
        .page_shape = page_shape,
        .mem_config = shard_strategy};
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = test_config.page_size(),
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(test_config.shard_parameters(), test_config.mem_config),
        .bottom_up = false};

    uint32_t buf_size = test_config.num_pages() * test_config.page_size();
    ReplicatedBufferConfig global_buffer_config{
        .size = buf_size,
    };

    auto buf = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());
    std::vector<uint32_t> src_vec(buf_size / sizeof(uint32_t), 0);
    std::iota(src_vec.begin(), src_vec.end(), 0);

    for (std::size_t logical_x = 0; logical_x < buf->device()->num_cols(); logical_x++) {
        for (std::size_t logical_y = 0; logical_y < buf->device()->num_rows(); logical_y++) {
            WriteShard(mesh_device_->mesh_command_queue(0), buf, src_vec, MeshCoordinate(logical_y, logical_x));
        }
    }

    for (std::size_t logical_x = 0; logical_x < buf->device()->num_cols(); logical_x++) {
        for (std::size_t logical_y = 0; logical_y < buf->device()->num_rows(); logical_y++) {
            std::vector<uint32_t> dst_vec = {};
            ReadShard(mesh_device_->mesh_command_queue(0), dst_vec, buf, MeshCoordinate(logical_y, logical_x));
            EXPECT_EQ(dst_vec, src_vec);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    DeviceLocalMeshBufferShardingTests,
    DeviceLocalMeshBufferShardingTest,
    ::testing::Combine(
        // num_pages_per_core
        ::testing::Values(
            std::array<uint32_t, 2>{1, 1},
            std::array<uint32_t, 2>{3, 137},
            std::array<uint32_t, 2>{67, 4},
            std::array<uint32_t, 2>{7, 11},
            std::array<uint32_t, 2>{2, 2}),
        // page_shape
        ::testing::Values(
            std::array<uint32_t, 2>{1, 1024},
            std::array<uint32_t, 2>{1, 2048},
            std::array<uint32_t, 2>{1, 4},
            std::array<uint32_t, 2>{32, 32},
            std::array<uint32_t, 2>{1, 120}),
        // shard_strategy
        ::testing::Values(
            TensorMemoryLayout::HEIGHT_SHARDED, TensorMemoryLayout::WIDTH_SHARDED, TensorMemoryLayout::BLOCK_SHARDED)));

TEST_F(MeshBufferTest2x4, SweepShardAndConcat) {
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};
    std::vector<Shape2D> global_buffer_shapes = {
        {64, 128}, {128, 128}, {32, 1024}, {1024, 32}, {512, 64}, {2048, 2048}};
    std::vector<Shape2D> shard_shapes = {{32, 32}, {32, 64}, {32, 128}, {128, 32}, {128, 32}, {512, 1024}};
    for (auto shard_orientation : {ShardOrientation::COL_MAJOR, ShardOrientation::ROW_MAJOR}) {
        for (int i = 0; i < global_buffer_shapes.size(); i++) {
            Shape2D global_buffer_shape = global_buffer_shapes[i];
            Shape2D shard_shape = shard_shapes[i];

            uint32_t global_buffer_size = global_buffer_shape.height() * global_buffer_shape.width() * sizeof(uint32_t);

            ShardedBufferConfig sharded_config{
                .global_size = global_buffer_size,
                .global_buffer_shape = global_buffer_shape,
                .shard_shape = shard_shape,
                .shard_orientation = shard_orientation,
            };

            auto mesh_buffer = MeshBuffer::create(sharded_config, per_device_buffer_config, mesh_device_.get());
            std::vector<uint32_t> src_vec =
                std::vector<uint32_t>(global_buffer_shape.height() * global_buffer_shape.width(), 0);
            std::iota(src_vec.begin(), src_vec.end(), 0);
            EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), mesh_buffer, src_vec);
            std::vector<uint32_t> dst_vec = {};
            EnqueueReadMeshBuffer(mesh_device_->mesh_command_queue(0), dst_vec, mesh_buffer);

            EXPECT_EQ(dst_vec, src_vec);
        }
    }
}

TEST_F(MeshBufferTestSuite, ConfigValidation) {
    const DeviceLocalBufferConfig device_local_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};

    // Unaligned shard shape
    EXPECT_ANY_THROW(MeshBuffer::create(
        ShardedBufferConfig{.global_size = 16 << 10, .global_buffer_shape = {64, 128}, .shard_shape = {32, 120}},
        device_local_config,
        mesh_device_.get()));

    // Number of shards exceeds the number of devices
    EXPECT_ANY_THROW(MeshBuffer::create(
        ShardedBufferConfig{.global_size = 16 << 10, .global_buffer_shape = {64, 128}, .shard_shape = {16, 16}},
        device_local_config,
        mesh_device_.get()));

    // Buffer with a global shape of 64x128 distributed across a 2x4 or 2x1 Mesh.
    auto buffer = MeshBuffer::create(
        ShardedBufferConfig{
            .global_size = 16 << 10,
            .global_buffer_shape = {128, 256},
            .shard_shape = {128 / mesh_device_->num_rows(), 256 / mesh_device_->num_cols()}},
        device_local_config,
        mesh_device_.get());
}

TEST_F(MeshBufferTestSuite, InterleavedShardsReadWrite) {
    constexpr uint32_t NUM_ITERS = 100;
    uint32_t seed = tt::parse_env("TT_METAL_SEED", 0);
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    for ([[maybe_unused]] auto buffer_type : {BufferType::L1, BufferType::DRAM}) {
        DeviceLocalBufferConfig per_device_buffer_config{
            .page_size = single_tile_size, .buffer_type = BufferType::L1, .bottom_up = false};

        std::uniform_int_distribution<int> gen_num_tiles(1, 1024);
        std::mt19937 rng(seed);
        for (int i = 0; i < NUM_ITERS; i++) {
            uint32_t num_random_tiles = gen_num_tiles(rng);
            ReplicatedBufferConfig global_buffer_config = {
                .size = num_random_tiles * single_tile_size,
            };

            std::shared_ptr<MeshBuffer> buf =
                MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

            std::vector<uint32_t> src_vec(num_random_tiles * single_tile_size / sizeof(uint32_t), 0);
            std::iota(src_vec.begin(), src_vec.end(), i);
            for (std::size_t logical_x = 0; logical_x < buf->device()->num_cols(); logical_x++) {
                for (std::size_t logical_y = 0; logical_y < buf->device()->num_rows(); logical_y++) {
                    WriteShard(mesh_device_->mesh_command_queue(0), buf, src_vec, MeshCoordinate(logical_y, logical_x));
                }
            }

            for (std::size_t logical_x = 0; logical_x < buf->device()->num_cols(); logical_x++) {
                for (std::size_t logical_y = 0; logical_y < buf->device()->num_rows(); logical_y++) {
                    if (!mesh_device_->impl().is_local(MeshCoordinate(logical_y, logical_x))) {
                        continue;
                    }
                    std::vector<uint32_t> dst_vec = {};
                    ReadShard(mesh_device_->mesh_command_queue(0), dst_vec, buf, MeshCoordinate(logical_y, logical_x));
                    EXPECT_EQ(dst_vec, src_vec);
                }
            }
        }
    }
}

TEST_F(MeshBufferTestSuite, RowMajorShardingAndReplication) {
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    std::vector<Shape2D> global_buffer_shapes = {{64, 256}, {128, 128}, {256, 2048}, {32, 512}, {512, 1024}};

    for (auto global_buffer_shape : global_buffer_shapes) {
        Shape2D shard_shape = {0, global_buffer_shape.width() / mesh_device_->num_cols()};
        // Mesh-Level Sharding Parameters for the MeshBufferView that will be read to verify correctness
        Shape2D global_buffer_read_shape = {
            global_buffer_shape.height() * mesh_device_->num_rows(), global_buffer_shape.width()};
        Shape2D shard_read_shape = {
            global_buffer_shape.height(), global_buffer_shape.width() / mesh_device_->num_cols()};

        uint32_t global_buffer_size = global_buffer_shape.height() * global_buffer_shape.width() * sizeof(uint32_t);
        auto shard_orientation = ShardOrientation::ROW_MAJOR;

        ShardedBufferConfig sharded_config{
            .global_size = global_buffer_size,
            .global_buffer_shape = global_buffer_shape,
            .shard_shape = shard_shape,
            .shard_orientation = shard_orientation,
        };
        // Initialize the ShardedBufferConfig for reading and verifying replicated data
        ShardedBufferConfig sharded_read_view_config{
            .global_size = global_buffer_read_shape.height() * global_buffer_read_shape.width() * sizeof(uint32_t),
            .global_buffer_shape = global_buffer_read_shape,
            .shard_shape = shard_read_shape,
            .shard_orientation = shard_orientation};

        auto mesh_buffer = MeshBuffer::create(sharded_config, per_device_buffer_config, mesh_device_.get());
        std::vector<uint32_t> src_vec =
            std::vector<uint32_t>(global_buffer_shape.height() * global_buffer_shape.width(), 0);
        std::iota(src_vec.begin(), src_vec.end(), 0);

        auto mesh_buffer_read_view = MeshBuffer::create(
            sharded_read_view_config, per_device_buffer_config, mesh_device_.get(), mesh_buffer->address());
        EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), mesh_buffer, src_vec);
        std::vector<uint32_t> dst_vec =
            std::vector<uint32_t>(global_buffer_read_shape.height() * global_buffer_read_shape.width(), 0);
        EnqueueReadMeshBuffer(mesh_device_->mesh_command_queue(0), dst_vec, mesh_buffer_read_view);

        for (int i = 0; i < dst_vec.size(); i++) {
            EXPECT_EQ(dst_vec[i], i % (src_vec.size()));
        }
    }
}

TEST_F(MeshBufferTestSuite, ColMajorShardingAndReplication) {
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    std::vector<Shape2D> global_buffer_shapes = {{256, 64}, {1024, 1024}, {256, 32}, {512, 64}, {2048, 256}};

    for (auto global_buffer_shape : global_buffer_shapes) {
        Shape2D shard_shape = {global_buffer_shape.height() / mesh_device_->num_rows(), 0};
        uint32_t global_buffer_size = global_buffer_shape.height() * global_buffer_shape.width() * sizeof(uint32_t);
        Shape2D global_buffer_read_shape = {
            global_buffer_shape.height(), global_buffer_shape.width() * mesh_device_->num_cols()};
        Shape2D shard_read_shape = {
            global_buffer_shape.height() / mesh_device_->num_rows(), global_buffer_shape.width()};

        ShardOrientation shard_orientation = ShardOrientation::COL_MAJOR;

        ShardedBufferConfig sharded_config{
            .global_size = global_buffer_size,
            .global_buffer_shape = global_buffer_shape,
            .shard_shape = shard_shape,
            .shard_orientation = shard_orientation,
        };

        ShardedBufferConfig sharded_read_view_config{
            .global_size = global_buffer_read_shape.height() * global_buffer_read_shape.width() * sizeof(uint32_t),
            .global_buffer_shape = global_buffer_read_shape,
            .shard_shape = shard_read_shape,
            .shard_orientation = ShardOrientation::ROW_MAJOR};

        auto mesh_buffer = MeshBuffer::create(sharded_config, per_device_buffer_config, mesh_device_.get());
        std::vector<uint32_t> src_vec =
            std::vector<uint32_t>(global_buffer_shape.height() * global_buffer_shape.width(), 0);
        std::iota(src_vec.begin(), src_vec.end(), 0);

        auto mesh_buffer_read_view = MeshBuffer::create(
            sharded_read_view_config, per_device_buffer_config, mesh_device_.get(), mesh_buffer->address());

        EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), mesh_buffer, src_vec);
        std::vector<uint32_t> dst_vec =
            std::vector<uint32_t>(global_buffer_read_shape.height() * global_buffer_read_shape.width(), 0);
        EnqueueReadMeshBuffer(mesh_device_->mesh_command_queue(0), dst_vec, mesh_buffer_read_view);
        for (int i = 0; i < dst_vec.size(); i++) {
            EXPECT_EQ(
                (i / global_buffer_read_shape.width()) * global_buffer_shape.width() + i % global_buffer_shape.width(),
                dst_vec[i]);
        }
    }
}

TEST_F(MeshBufferTestSuite, MultiShardReadWrite) {
    constexpr uint32_t NUM_ITERS = 50;
    uint32_t seed = tt::parse_env("TT_METAL_SEED", 0);
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    std::uniform_int_distribution<int> gen_num_datums(32, 128);
    std::mt19937 rng(seed);

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    distributed::MeshCoordinateRange coord_range(mesh_device_->shape());

    uint32_t rows = mesh_device_->num_rows();
    uint32_t cols = mesh_device_->num_cols();
    uint32_t num_devices = rows * cols;

    for (auto shard_orientation : {ShardOrientation::COL_MAJOR, ShardOrientation::ROW_MAJOR}) {
        for (int i = 0; i < NUM_ITERS; i++) {
            Shape2D global_buffer_shape = {
                gen_num_datums(rng) * constants::TILE_HEIGHT * rows,
                gen_num_datums(rng) * constants::TILE_WIDTH * cols};
            Shape2D shard_shape = {global_buffer_shape.height() / rows, global_buffer_shape.width() / cols};
            uint32_t global_buffer_size = global_buffer_shape.height() * global_buffer_shape.width() * sizeof(uint32_t);
            ShardedBufferConfig sharded_config{
                .global_size = global_buffer_size,
                .global_buffer_shape = global_buffer_shape,
                .shard_shape = shard_shape,
                .shard_orientation = shard_orientation,
            };
            auto mesh_buffer = MeshBuffer::create(sharded_config, per_device_buffer_config, mesh_device_.get());

            std::vector<uint32_t> src_vec =
                std::vector<uint32_t>(global_buffer_size / num_devices / sizeof(uint32_t), 0);
            std::iota(src_vec.begin(), src_vec.end(), i);
            std::unordered_map<distributed::MeshCoordinate, std::vector<uint32_t>> dst_vec = {};
            std::vector<distributed::ShardDataTransfer> input_shards = {};
            std::vector<distributed::ShardDataTransfer> output_shards = {};

            for (const auto& coord : coord_range) {
                input_shards.push_back(distributed::ShardDataTransfer{coord}.host_data(src_vec.data()));
            }
            for (const auto& coord : coord_range) {
                dst_vec[coord] = std::vector<uint32_t>(global_buffer_size / num_devices / sizeof(uint32_t), 0);
                output_shards.push_back(distributed::ShardDataTransfer{coord}.host_data(dst_vec[coord].data()));
            }

            mesh_device_->mesh_command_queue(0).enqueue_write_shards(mesh_buffer, input_shards, false);
            mesh_device_->mesh_command_queue(0).enqueue_read_shards(output_shards, mesh_buffer, true);

            for (auto& dst : dst_vec) {
                EXPECT_EQ(dst.second, src_vec);
            }
        }
    }
}

TEST_F(MeshBufferTestSuite, MultiShardReadWriteMultiThread) {
    constexpr uint32_t NUM_ITERS = 50;
    uint32_t seed = tt::parse_env("TT_METAL_SEED", 0);
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    std::vector<std::thread> threads;
    for (int thread_idx = 0; thread_idx < 2; thread_idx += 1) {
        threads.push_back(std::thread([&]() {
            std::uniform_int_distribution<int> gen_num_datums(32, 128);
            std::mt19937 rng(seed);

            DeviceLocalBufferConfig per_device_buffer_config{
                .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

            distributed::MeshCoordinateRange coord_range(mesh_device_->shape());

            uint32_t rows = mesh_device_->num_rows();
            uint32_t cols = mesh_device_->num_cols();
            uint32_t num_devices = rows * cols;

            for (auto shard_orientation : {ShardOrientation::COL_MAJOR, ShardOrientation::ROW_MAJOR}) {
                for (int i = 0; i < NUM_ITERS; i++) {
                    Shape2D global_buffer_shape = {
                        gen_num_datums(rng) * constants::TILE_HEIGHT * rows,
                        gen_num_datums(rng) * constants::TILE_WIDTH * cols};
                    Shape2D shard_shape = {global_buffer_shape.height() / rows, global_buffer_shape.width() / cols};
                    uint32_t global_buffer_size =
                        global_buffer_shape.height() * global_buffer_shape.width() * sizeof(uint32_t);
                    ShardedBufferConfig sharded_config{
                        .global_size = global_buffer_size,
                        .global_buffer_shape = global_buffer_shape,
                        .shard_shape = shard_shape,
                        .shard_orientation = shard_orientation,
                    };
                    auto mesh_buffer = MeshBuffer::create(sharded_config, per_device_buffer_config, mesh_device_.get());

                    std::vector<uint32_t> src_vec =
                        std::vector<uint32_t>(global_buffer_size / num_devices / sizeof(uint32_t), 0);
                    std::iota(src_vec.begin(), src_vec.end(), i);
                    std::unordered_map<distributed::MeshCoordinate, std::vector<uint32_t>> dst_vec = {};
                    std::vector<distributed::ShardDataTransfer> input_shards = {};
                    std::vector<distributed::ShardDataTransfer> output_shards = {};

                    for (const auto& coord : coord_range) {
                        input_shards.push_back(distributed::ShardDataTransfer{coord}.host_data(src_vec.data()));
                    }
                    for (const auto& coord : coord_range) {
                        dst_vec[coord] = std::vector<uint32_t>(global_buffer_size / num_devices / sizeof(uint32_t), 0);
                        output_shards.push_back(distributed::ShardDataTransfer{coord}.host_data(dst_vec[coord].data()));
                    }

                    mesh_device_->mesh_command_queue(0).enqueue_write_shards(mesh_buffer, input_shards, false);
                    mesh_device_->mesh_command_queue(0).enqueue_read_shards(output_shards, mesh_buffer, true);

                    for (auto& dst : dst_vec) {
                        EXPECT_EQ(dst.second, src_vec);
                    }
                }
            }
        }));
    }
    for (auto& thread : threads) {
        thread.join();
    }
}

TEST_F(MeshBufferTestSuite, EnqueueReadShardsWithPinnedMemoryFullRange) {
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    // Use a replicated mesh buffer so per-device buffers are interleaved (not sharded)
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    // Make the buffer multiple tiles to exercise multi-page transfers
    const uint32_t tiles_per_device = 128;
    const uint32_t bytes_per_device = tiles_per_device * single_tile_size;

    ReplicatedBufferConfig global_buffer_config{.size = bytes_per_device};
    auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    // Prepare source data and write it to a single shard (0,0)
    std::vector<uint32_t> src(bytes_per_device / sizeof(uint32_t), 0);
    std::iota(src.begin(), src.end(), 0);

    distributed::MeshCoordinate coord(0, 0);
    auto write_transfer = distributed::ShardDataTransfer{coord}
                              .host_data(static_cast<void*>(const_cast<uint32_t*>(src.data())))
                              .region(BufferRegion(0, bytes_per_device));
    mesh_device_->mesh_command_queue(0).enqueue_write_shards(mesh_buffer, {write_transfer}, /*blocking=*/true);

    // Prepare destination buffer and pin the entire destination range for the target shard
    auto dst = std::make_shared<vector_aligned<uint32_t>>(bytes_per_device / sizeof(uint32_t), 0);
    uint32_t* dst_ptr_aligned = reinterpret_cast<uint32_t*>(dst->data());

    // Create HostBuffer on top of dst
    HostBuffer host_buffer(
        ttsl::Span<uint32_t>(dst_ptr_aligned, bytes_per_device / sizeof(uint32_t)), MemoryPin(dst));

    auto coordinate_range_set = MeshCoordinateRangeSet(MeshCoordinateRange(coord, coord));
    auto pinned_unique = experimental::PinnedMemory::Create(
        *mesh_device_,
        coordinate_range_set,
        host_buffer,
        /*map_to_noc=*/true);
    std::shared_ptr<experimental::PinnedMemory> pinned_shared = std::move(pinned_unique);

    // Read back using enqueue_read_shards with pinned_memory populated
    auto read_transfer = distributed::ShardDataTransfer{coord}
                             .host_data(static_cast<void*>(dst_ptr_aligned))
                             .region(BufferRegion(0, bytes_per_device));
    experimental::ShardDataTransferSetPinnedMemory(read_transfer, pinned_shared);
    CommandQueueTraffic traffic(*mesh_device_, coord, mesh_device_->mesh_command_queue(0));
    mesh_device_->mesh_command_queue(0).enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);
    EXPECT_LT(traffic.completion_bytes(), bytes_per_device) << "the read went through the completion queue";

    std::vector<uint32_t> dst_aligned(dst_ptr_aligned, dst_ptr_aligned + (bytes_per_device / sizeof(uint32_t)));

    EXPECT_EQ(dst_aligned, src);
}

// Writes the second half of each double-width host row to consecutive pages 20..4019 of every shard, in DRAM and L1,
// with pages that are aligned (64 bytes) and not (40 bytes), and reads them back whole and as that region. Each strided
// write is over 128 KB, so fast dispatch splits it into several commands.
void write_shards_with_host_page_stride(MeshDevice& mesh_device) {
    constexpr uint32_t num_pages = 4096, first_page = 20, written_pages = 4000;
    for (BufferType buffer_type : {BufferType::DRAM, BufferType::L1}) {
        for (uint32_t page_words : {16u, 10u}) {
            const uint32_t page_size = page_words * sizeof(uint32_t);
            DeviceLocalBufferConfig per_device_buffer_config{
                .page_size = page_size, .buffer_type = buffer_type, .bottom_up = true};
            ReplicatedBufferConfig global_buffer_config{.size = num_pages * page_size};
            auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, &mesh_device);

            std::vector<uint32_t> rows(written_pages * 2 * page_words);
            std::iota(rows.begin(), rows.end(), 0);
            std::vector<uint32_t> expected(num_pages * page_words, 0);
            for (uint32_t i = 0; i < written_pages; i++) {
                std::copy_n(
                    rows.begin() + ((i * 2 + 1) * page_words),
                    page_words,
                    expected.begin() + ((first_page + i) * page_words));
            }
            const std::vector<uint32_t> expected_region(
                expected.begin() + (first_page * page_words),
                expected.begin() + ((first_page + written_pages) * page_words));

            auto& cq = mesh_device.mesh_command_queue();
            std::vector<uint32_t> zeros(expected.size(), 0);
            for (const auto& coord : MeshCoordinateRange(mesh_device.shape())) {
                SCOPED_TRACE(
                    testing::Message() << (buffer_type == BufferType::L1 ? "L1" : "DRAM") << ", page size " << page_size
                                       << ", shard " << coord);
                auto clear =
                    ShardDataTransfer{coord}.host_data(zeros.data()).region(BufferRegion(0, num_pages * page_size));
                auto write = ShardDataTransfer{coord}
                                 .host_data(rows.data() + page_words)
                                 .region(BufferRegion(first_page * page_size, written_pages * page_size));
                experimental::ShardDataTransferSetHostPageStride(write, 2 * page_size);
                cq.enqueue_write_shards(mesh_buffer, {clear}, /*blocking=*/false);
                cq.enqueue_write_shards(mesh_buffer, {write}, /*blocking=*/false);

                std::vector<uint32_t> dst(expected.size());
                cq.enqueue_read_shards(
                    {ShardDataTransfer{coord}.host_data(dst.data())}, mesh_buffer, /*blocking=*/true);
                EXPECT_EQ(dst, expected);

                std::vector<uint32_t> region_dst(expected_region.size());
                cq.enqueue_read_shards(
                    {ShardDataTransfer{coord}.host_data(region_dst.data()).region(write.region())},
                    mesh_buffer,
                    /*blocking=*/true);
                EXPECT_EQ(region_dst, expected_region);
            }
        }
    }
}

TEST_F(MeshBufferTestSuite, EnqueueWriteShardsWithHostPageStride) { write_shards_with_host_page_stride(*mesh_device_); }

TEST_F(SlowDispatchMeshBufferTest, WriteShardsWithHostPageStride) { write_shards_with_host_page_stride(*mesh_device_); }

// Writes pages 6..10 of 4 shards of 4 pages: the region starts inside the second shard and ends inside the third.
void write_sharded_region(MeshDevice& mesh_device) {
    constexpr uint32_t page_size = 64, page_words = page_size / sizeof(uint32_t);
    constexpr uint32_t num_pages = 16, first_page = 6, written_pages = 5;
    const ShardSpecBuffer shard_spec(
        NodeRangeSet(NodeRange(NodeCoord(0, 0), NodeCoord(0, 3))),
        {4, 1},
        ShardOrientation::ROW_MAJOR,
        {1, 1},
        {num_pages, 1});
    const DeviceLocalBufferConfig local{
        .page_size = page_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED)};
    auto mesh_buffer = MeshBuffer::create(ReplicatedBufferConfig{.size = num_pages * page_size}, local, &mesh_device);

    std::vector<uint32_t> src(num_pages * page_words);
    std::iota(src.begin(), src.end(), 1);
    std::vector<uint32_t> expected(num_pages * page_words, 0);
    std::copy_n(src.begin(), written_pages * page_words, expected.begin() + (first_page * page_words));

    const MeshCoordinate coord(0, 0);
    auto& cq = mesh_device.mesh_command_queue();
    std::vector<uint32_t> zeros(expected.size(), 0);
    cq.enqueue_write_shards(mesh_buffer, {ShardDataTransfer{coord}.host_data(zeros.data())}, /*blocking=*/false);
    cq.enqueue_write_shards(
        mesh_buffer,
        {ShardDataTransfer{coord}
             .host_data(src.data())
             .region(BufferRegion(first_page * page_size, written_pages * page_size))},
        /*blocking=*/false);

    std::vector<uint32_t> dst(expected.size());
    cq.enqueue_read_shards({ShardDataTransfer{coord}.host_data(dst.data())}, mesh_buffer, /*blocking=*/true);
    EXPECT_EQ(dst, expected);
}

TEST_F(MeshBufferTestSuite, EnqueueWriteShardedRegion) { write_sharded_region(*mesh_device_); }

TEST_F(SlowDispatchMeshBufferTest, WriteShardedRegion) { write_sharded_region(*mesh_device_); }

TEST_F(MeshBufferTestSuite, EnqueueReadWithDistributedHostBufferAndPinnedMemory) {
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    // Use a replicated mesh buffer so per-device buffers are interleaved (not sharded)
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    // Make the buffer multiple tiles to exercise multi-page transfers
    const uint32_t tiles_per_device = 128;
    const uint32_t bytes_per_device = tiles_per_device * single_tile_size;

    ReplicatedBufferConfig global_buffer_config{.size = bytes_per_device};
    auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    // Prepare source data and write it to a single shard (0,0)
    std::vector<uint32_t> src(bytes_per_device / sizeof(uint32_t), 0);
    std::iota(src.begin(), src.end(), 0);

    distributed::MeshCoordinate coord(0, 0);
    auto write_transfer = distributed::ShardDataTransfer{coord}
                              .host_data(static_cast<void*>(const_cast<uint32_t*>(src.data())))
                              .region(BufferRegion(0, bytes_per_device));
    mesh_device_->mesh_command_queue(0).enqueue_write_shards(mesh_buffer, {write_transfer}, /*blocking=*/true);

    // Prepare destination buffer and pin the entire destination range for the target shard
    auto dst = std::make_shared<vector_aligned<uint32_t>>(bytes_per_device / sizeof(uint32_t), 0);
    uint32_t* dst_ptr_aligned = reinterpret_cast<uint32_t*>(dst->data());

    // Create HostBuffer on top of dst
    HostBuffer host_buffer(
        ttsl::Span<uint32_t>(dst_ptr_aligned, bytes_per_device / sizeof(uint32_t)), MemoryPin(dst));

    auto coordinate_range_set = MeshCoordinateRangeSet(MeshCoordinateRange(coord, coord));
    auto pinned_shared = experimental::PinnedMemory::Create(
        *mesh_device_,
        coordinate_range_set,
        host_buffer,
        /*map_to_noc=*/true);

    // Create DistributedHostBuffer and add the HostBuffer as a shard
    auto distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
    distributed_host_buffer.emplace_shard(coord, [&host_buffer]() { return host_buffer; });

    // Read back using enqueue_read with DistributedHostBuffer
    CommandQueueTraffic traffic(*mesh_device_, coord, mesh_device_->mesh_command_queue(0));
    mesh_device_->mesh_command_queue(0).enqueue_read(
        mesh_buffer, distributed_host_buffer, std::nullopt, /*blocking=*/true);
    EXPECT_LT(traffic.completion_bytes(), bytes_per_device) << "the read went through the completion queue";

    std::vector<uint32_t> dst_aligned(dst_ptr_aligned, dst_ptr_aligned + (bytes_per_device / sizeof(uint32_t)));

    EXPECT_EQ(dst_aligned, src);
}

TEST_F(MeshBufferTestSuite, PinnedMemoryCacheUpgradesCoverageForSameHostBuffer) {
    if (tt::tt_metal::MetalContext::instance().rtoptions().get_pinned_memory_cache_limit_bytes() == 0) {
        GTEST_SKIP() << "Pinned memory cache is disabled";
        return;
    }
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }

    if (mesh_device_->num_devices() < 2) {
        GTEST_SKIP() << "Requires at least two devices in the mesh";
        return;
    }

    constexpr int device_read_align = 64;
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
        << "Source vector alignment must be equal to PCIE read alignment: " << hal.get_read_alignment(HalMemType::HOST)
        << std::endl;

    const uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);
    const auto num_words = single_tile_size / sizeof(uint32_t);
    auto src =
        std::make_shared<std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>>(num_words, 0);
    std::iota(src->begin(), src->end(), 0);

    HostBuffer host_buffer(ttsl::Span<uint32_t>(src->data(), num_words), MemoryPin(src));

    const auto first_coord = *MeshCoordinateRange(mesh_device_->shape()).begin();
    const auto single_coord_range = MeshCoordinateRangeSet(MeshCoordinateRange(first_coord, first_coord));
    auto single_coord_pin =
        experimental::PinnedMemoryCache::instance().try_pin(*mesh_device_, single_coord_range, host_buffer, true);
    ASSERT_TRUE(single_coord_pin);
    EXPECT_EQ(single_coord_pin->get_device_ids().size(), 1);
    single_coord_pin.reset();

    const auto full_range = MeshCoordinateRangeSet(MeshCoordinateRange(mesh_device_->shape()));
    auto full_mesh_pin =
        experimental::PinnedMemoryCache::instance().try_pin(*mesh_device_, full_range, host_buffer, true);
    ASSERT_TRUE(full_mesh_pin);
    EXPECT_EQ(full_mesh_pin->get_device_ids().size(), mesh_device_->num_devices());

    auto repeated_full_mesh_pin =
        experimental::PinnedMemoryCache::instance().try_pin(*mesh_device_, full_range, host_buffer, true);
    ASSERT_TRUE(repeated_full_mesh_pin);
    EXPECT_EQ(repeated_full_mesh_pin.get(), full_mesh_pin.get());
}

TEST_F(MeshBufferTestSuite, PinnedMemoryCacheEvictsOldestEntryToStayWithinLimit) {
    if (tt::tt_metal::MetalContext::instance().rtoptions().get_pinned_memory_cache_limit_bytes() == 0) {
        GTEST_SKIP() << "Pinned memory cache is disabled";
        return;
    }
    const auto pinning_params = experimental::GetMemoryPinningParameters(*mesh_device_);
    if (!pinning_params.can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }
    if (pinning_params.max_pins < 2) {
        GTEST_SKIP() << "Requires enough pin slots to keep two cache entries resident";
        return;
    }

    constexpr int device_read_align = 64;
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
        << "Source vector alignment must be equal to PCIE read alignment: " << hal.get_read_alignment(HalMemType::HOST)
        << std::endl;

    const uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);
    const auto num_words = single_tile_size / sizeof(uint32_t);
    using AlignedVector = std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>;
    auto src0 = std::make_shared<AlignedVector>(num_words, 0);
    auto src1 = std::make_shared<AlignedVector>(num_words, 1);
    auto src2 = std::make_shared<AlignedVector>(num_words, 2);

    HostBuffer host_buffer0(ttsl::Span<uint32_t>(src0->data(), num_words), MemoryPin(src0));
    HostBuffer host_buffer1(ttsl::Span<uint32_t>(src1->data(), num_words), MemoryPin(src1));
    HostBuffer host_buffer2(ttsl::Span<uint32_t>(src2->data(), num_words), MemoryPin(src2));

    const auto first_coord = *MeshCoordinateRange(mesh_device_->shape()).begin();
    const auto single_coord_range = MeshCoordinateRangeSet(MeshCoordinateRange(first_coord, first_coord));
    ScopedPinnedMemoryCacheLimit cache_limit(2 * single_tile_size);

    auto first_pin =
        experimental::PinnedMemoryCache::instance().try_pin(*mesh_device_, single_coord_range, host_buffer0, true);
    ASSERT_TRUE(first_pin);
    std::weak_ptr<experimental::PinnedMemory> first_weak = first_pin;
    first_pin.reset();

    auto second_pin =
        experimental::PinnedMemoryCache::instance().try_pin(*mesh_device_, single_coord_range, host_buffer1, true);
    ASSERT_TRUE(second_pin);
    std::weak_ptr<experimental::PinnedMemory> second_weak = second_pin;
    second_pin.reset();

    auto third_pin =
        experimental::PinnedMemoryCache::instance().try_pin(*mesh_device_, single_coord_range, host_buffer2, true);
    ASSERT_TRUE(third_pin);
    third_pin.reset();

    EXPECT_TRUE(first_weak.expired());
    EXPECT_FALSE(second_weak.expired());
}

TEST_F(MeshBufferTestSuite, EnqueueReadShardsWithPinnedMemoryFullRangeUnaligned) {
    if (!experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    // Use a replicated mesh buffer so per-device buffers are interleaved (not sharded)
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    // Make the buffer multiple tiles to exercise multi-page transfers
    const uint32_t tiles_per_device = 128;
    const uint32_t bytes_per_device = tiles_per_device * single_tile_size;

    ReplicatedBufferConfig global_buffer_config{.size = bytes_per_device};
    auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    // Prepare source data and write it to a single shard (0,0)
    std::vector<uint8_t> src(bytes_per_device, 0);
    std::iota(src.begin(), src.end(), 0);

    distributed::MeshCoordinate coord(0, 0);
    auto write_transfer =
        distributed::ShardDataTransfer{coord}.host_data(src.data()).region(BufferRegion(0, bytes_per_device));
    mesh_device_->mesh_command_queue(0).enqueue_write_shards(mesh_buffer, {write_transfer}, /*blocking=*/true);

    constexpr size_t unaligned_shift = 3;
    // Prepare destination buffer and pin the entire destination range for the target shard
    auto dst = std::make_shared<vector_aligned<uint8_t>>(bytes_per_device + unaligned_shift, 0);
    uint8_t* dst_ptr_unaligned = dst->data() + unaligned_shift;

    // Create HostBuffer on top of dst
    HostBuffer host_buffer(ttsl::Span<uint8_t>(dst_ptr_unaligned, bytes_per_device), MemoryPin(dst));

    auto coordinate_range_set = MeshCoordinateRangeSet(MeshCoordinateRange(coord, coord));
    auto pinned_shared = experimental::PinnedMemory::Create(
        *mesh_device_,
        coordinate_range_set,
        host_buffer,
        /*map_to_noc=*/true);

    // Read back using enqueue_read_shards with pinned_memory populated
    auto read_transfer = distributed::ShardDataTransfer{coord}
                             .host_data(static_cast<void*>(dst_ptr_unaligned))
                             .region(BufferRegion(0, bytes_per_device));
    mesh_device_->mesh_command_queue(0).enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);

    std::vector<uint8_t> dst_aligned(dst_ptr_unaligned, dst_ptr_unaligned + bytes_per_device);

    EXPECT_EQ(dst_aligned, src);
}

TEST_F(MeshBufferTestSuite, EnqueueWriteShardsWithPinnedMemoryFullRange) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    // Use a replicated mesh buffer so per-device buffers are interleaved (not sharded)
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    // Make the buffer multiple tiles to exercise multi-page transfers
    const uint32_t tiles_per_device = 128;
    const uint32_t bytes_per_device = tiles_per_device * single_tile_size;

    ReplicatedBufferConfig global_buffer_config{.size = bytes_per_device};
    auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    constexpr int device_read_align{64};
    ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
        << "Source vector alignment must be equal to PCIE read alignment: " << hal.get_read_alignment(HalMemType::HOST)
        << std::endl;
    // Prepare write source buffer and pin the entire destination range for the target shard
    auto src = std::make_shared<std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>>(
        bytes_per_device / sizeof(uint32_t), 0);
    std::iota(src->begin(), src->end(), 0);
    // Create HostBuffer on top of src
    HostBuffer host_buffer(ttsl::Span<uint32_t>(src->data(), bytes_per_device / sizeof(uint32_t)), MemoryPin(src));
    // Prepare read destination buffer. Use aigned vector for ease of verification with src above.
    auto dst = std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>(
        bytes_per_device / sizeof(uint32_t), 0);

    distributed::MeshCoordinateRange coord_range(mesh_device_->shape());
    auto pinned_shared = tt_metal::experimental::PinnedMemory::Create(
        *mesh_device_,
        MeshCoordinateRangeSet(coord_range),
        host_buffer,
        /*map_to_noc=*/true);
    ASSERT_TRUE(pinned_shared);
    for (auto coord : coord_range) {
        log_info(tt::LogTest, "Testing writing from pinned memory to shard at coord {}", coord);
        auto distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
        distributed_host_buffer.emplace_shard(coord, [&host_buffer]() { return host_buffer; });
        CommandQueueTraffic traffic(*mesh_device_, coord, mesh_device_->mesh_command_queue(0));
        mesh_device_->mesh_command_queue(0).enqueue_write(mesh_buffer, distributed_host_buffer, /*blocking=*/false);
        EXPECT_LT(traffic.issue_bytes(), bytes_per_device) << "the write went through the issue queue";

        // Read back via hugepage
        std::fill(dst.begin(), dst.end(), 0);
        auto read_transfer = distributed::ShardDataTransfer{coord}
                                 .host_data(static_cast<void*>(dst.data()))
                                 .region(BufferRegion(0, bytes_per_device));
        mesh_device_->mesh_command_queue(0).enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);
        EXPECT_EQ(*src, dst);
    }
}

// A region write from pinned memory takes its host pointer as the region's first byte, as the unpinned path does.
TEST_F(MeshBufferTestSuite, EnqueueWriteShardsWithPinnedMemoryRegion) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }
    const uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};
    const uint32_t tiles_per_device = 128;
    const uint32_t bytes_per_device = tiles_per_device * single_tile_size;
    ReplicatedBufferConfig global_buffer_config{.size = bytes_per_device};
    auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    // Pages [32, 64) come from the same pages of a pinned image of the whole buffer. Reading from the pointer plus the
    // region offset would take pages [64, 96) instead, which are still inside the pinned range.
    const uint32_t region_first_page = 32;
    const uint32_t region_num_pages = 32;
    const BufferRegion region(region_first_page * single_tile_size, region_num_pages * single_tile_size);

    constexpr int device_read_align{64};
    using AlignedWords = std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>;
    auto src = std::make_shared<AlignedWords>(bytes_per_device / sizeof(uint32_t), 0);
    std::iota(src->begin(), src->end(), 0);
    HostBuffer host_buffer(ttsl::Span<uint32_t>(src->data(), src->size()), MemoryPin(src));
    AlignedWords zeros(bytes_per_device / sizeof(uint32_t), 0);
    AlignedWords dst(bytes_per_device / sizeof(uint32_t), 0);

    AlignedWords expected = zeros;
    const auto region_first_word = region.offset / sizeof(uint32_t);
    const auto region_end_word = region_first_word + (region.size / sizeof(uint32_t));
    std::copy(src->begin() + region_first_word, src->begin() + region_end_word, expected.begin() + region_first_word);

    distributed::MeshCoordinateRange coord_range(mesh_device_->shape());
    auto pinned_shared = tt_metal::experimental::PinnedMemory::Create(
        *mesh_device_,
        MeshCoordinateRangeSet(coord_range),
        host_buffer,
        /*map_to_noc=*/true);
    ASSERT_TRUE(pinned_shared);
    auto& cq = mesh_device_->mesh_command_queue(0);
    for (const auto& coord : coord_range) {
        auto clear_transfer = distributed::ShardDataTransfer{coord}
                                  .host_data(static_cast<void*>(zeros.data()))
                                  .region(BufferRegion(0, bytes_per_device));
        cq.enqueue_write_shards(mesh_buffer, {clear_transfer}, /*blocking=*/true);

        auto write_transfer =
            distributed::ShardDataTransfer{coord}
                .host_data(static_cast<void*>(reinterpret_cast<uint8_t*>(src->data()) + region.offset))
                .region(region);
        tt_metal::experimental::ShardDataTransferSetPinnedMemory(write_transfer, pinned_shared);
        CommandQueueTraffic traffic(*mesh_device_, coord, cq);
        cq.enqueue_write_shards(mesh_buffer, {write_transfer}, /*blocking=*/false);
        EXPECT_LT(traffic.issue_bytes(), region.size)
            << "shard " << coord << ": the write went through the issue queue";

        // Read back the whole shard through the hugepage.
        std::fill(dst.begin(), dst.end(), 0);
        auto read_transfer = distributed::ShardDataTransfer{coord}
                                 .host_data(static_cast<void*>(dst.data()))
                                 .region(BufferRegion(0, bytes_per_device));
        cq.enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);
        const auto first_mismatch = static_cast<size_t>(
            std::distance(expected.begin(), std::mismatch(expected.begin(), expected.end(), dst.begin()).first));
        EXPECT_EQ(first_mismatch, expected.size()) << "shard " << coord << ": word " << first_mismatch << " is "
                                                   << dst[first_mismatch] << ", expected " << expected[first_mismatch];
    }
}

TEST_F(MeshBufferTestSuite, EnqueueWriteShardsWithPinnedMemoryWaitsOnClose) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    const uint32_t tiles_per_device = 128;
    const uint32_t bytes_per_device = tiles_per_device * single_tile_size;

    ReplicatedBufferConfig global_buffer_config{.size = bytes_per_device};
    auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    constexpr int device_read_align{64};
    ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
        << "Source vector alignment must be equal to PCIE read alignment: " << hal.get_read_alignment(HalMemType::HOST)
        << std::endl;

    auto src = std::make_shared<std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>>(
        bytes_per_device / sizeof(uint32_t), 0);
    std::iota(src->begin(), src->end(), 0);
    std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>> dst(
        bytes_per_device / sizeof(uint32_t), 0);

    distributed::MeshCoordinate coord(0, 0);
    {
        HostBuffer host_buffer(
            ttsl::Span<uint32_t>(src->data(), bytes_per_device / sizeof(uint32_t)), MemoryPin(src));
        auto pinned_shared = tt_metal::experimental::PinnedMemory::Create(
            *mesh_device_,
            MeshCoordinateRangeSet(MeshCoordinateRange(coord, coord)),
            host_buffer,
            /*map_to_noc=*/true);
        ASSERT_TRUE(pinned_shared);

        auto distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
        distributed_host_buffer.emplace_shard(coord, [&host_buffer]() { return host_buffer; });
        CommandQueueTraffic traffic(*mesh_device_, coord, mesh_device_->mesh_command_queue(0));
        mesh_device_->mesh_command_queue(0).enqueue_write(mesh_buffer, distributed_host_buffer, /*blocking=*/false);
        EXPECT_LT(traffic.issue_bytes(), bytes_per_device) << "the write went through the issue queue";
    }

    auto read_transfer = distributed::ShardDataTransfer{coord}
                             .host_data(static_cast<void*>(dst.data()))
                             .region(BufferRegion(0, bytes_per_device));
    mesh_device_->mesh_command_queue(0).enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);
    EXPECT_EQ(*src, dst);
}

TEST_F(MeshBufferTestSuite, EnqueueWriteShardsWithPinnedMemoryFullRangeLargePage) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }
    // Size must be larger than max_prefetch_cmd_size.
    uint32_t single_tile_size = 2 * 1024 * 1024;

    // Use a replicated mesh buffer so per-device buffers are interleaved (not sharded)
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    // Make the buffer multiple tiles to exercise multi-page transfers
    const uint32_t tiles_per_device = 12;
    const uint32_t bytes_per_device = tiles_per_device * single_tile_size;

    ReplicatedBufferConfig global_buffer_config{.size = bytes_per_device};
    auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    constexpr int device_read_align{64};
    ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
        << "Source vector alignment must be equal to PCIE read alignment: " << hal.get_read_alignment(HalMemType::HOST)
        << std::endl;
    // Prepare write source buffer and pin the entire destination range for the target shard
    auto src = std::make_shared<std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>>(
        bytes_per_device / sizeof(uint32_t), 0);
    std::iota(src->begin(), src->end(), 0);
    // Create HostBuffer on top of src
    HostBuffer host_buffer(ttsl::Span<uint32_t>(src->data(), bytes_per_device / sizeof(uint32_t)), MemoryPin(src));
    // Prepare read destination buffer. Use aigned vector for ease of verification with src above.
    auto dst = std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>(
        bytes_per_device / sizeof(uint32_t), 0);

    distributed::MeshCoordinateRange coord_range(mesh_device_->shape());
    auto pinned_shared = tt_metal::experimental::PinnedMemory::Create(
        *mesh_device_,
        MeshCoordinateRangeSet(coord_range),
        host_buffer,
        /*map_to_noc=*/true);
    ASSERT_TRUE(pinned_shared);
    for (auto coord : coord_range) {
        log_info(tt::LogTest, "Testing writing from pinned memory to shard at coord {}", coord);
        auto distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
        distributed_host_buffer.emplace_shard(coord, [&host_buffer]() { return host_buffer; });

        CommandQueueTraffic traffic(*mesh_device_, coord, mesh_device_->mesh_command_queue(0));
        mesh_device_->mesh_command_queue(0).enqueue_write(mesh_buffer, distributed_host_buffer, /*blocking=*/false);
        EXPECT_LT(traffic.issue_bytes(), bytes_per_device) << "the write went through the issue queue";

        // Read back via hugepage
        std::fill(dst.begin(), dst.end(), 0);
        auto read_transfer = distributed::ShardDataTransfer{coord}
                                 .host_data(static_cast<void*>(dst.data()))
                                 .region(BufferRegion(0, bytes_per_device));
        mesh_device_->mesh_command_queue(0).enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);
        EXPECT_EQ(*src, dst);
    }
}

// The pinned path sends the whole buffer in one paged write, whose byte count the dispatcher holds in 32 bits.
TEST_F(MeshBufferTestSuite, EnqueueWriteShardsWithPinnedMemoryOver4GiB) {
    constexpr uint64_t page_size = 4096;
    constexpr uint64_t buffer_size = (uint64_t{1} << 32) + page_size;
    const auto pinning_parameters = tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_);
    if (!pinning_parameters.can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }
    if (pinning_parameters.max_total_pin_size < buffer_size) {
        GTEST_SKIP() << "Pinned memory limit (" << pinning_parameters.max_total_pin_size
                     << " B) is smaller than buffer size (" << buffer_size << " B)";
    }
    const Allocator& allocator = *mesh_device_->allocator();
    if (allocator.get_bank_size(BufferType::DRAM) * allocator.get_num_banks(BufferType::DRAM) < buffer_size) {
        GTEST_SKIP() << "Device DRAM is smaller than buffer size (" << buffer_size << " B)";
    }

    const DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = page_size, .buffer_type = BufferType::DRAM, .bottom_up = true};
    const auto mesh_buffer =
        MeshBuffer::create(ReplicatedBufferConfig{.size = buffer_size}, per_device_buffer_config, mesh_device_.get());

    constexpr int device_read_align = 64;
    using AlignedWords = std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>;
    const auto source = std::make_shared<AlignedWords>(buffer_size / sizeof(uint32_t));
    const uint32_t seed = std::random_device{}();
    std::iota(source->begin(), source->end(), seed);
    HostBuffer host_buffer(ttsl::Span<uint32_t>(source->data(), source->size()), MemoryPin(source));

    const MeshCoordinate coord(0, 0);
    const auto pinned_memory = tt_metal::experimental::PinnedMemory::Create(
        *mesh_device_, MeshCoordinateRangeSet(MeshCoordinateRange(coord)), host_buffer, /*map_to_noc=*/true);
    ASSERT_TRUE(pinned_memory);
    if (!pinned_memory->get_noc_addr(mesh_device_->impl().get_device(coord)->id()).has_value()) {
        GTEST_SKIP() << "Pinned memory has no NOC address for device at coord " << coord;
    }

    auto write_transfer = distributed::ShardDataTransfer{coord}.host_data(source->data());
    tt_metal::experimental::ShardDataTransferSetPinnedMemory(write_transfer, pinned_memory);
    auto& command_queue = mesh_device_->mesh_command_queue(0);
    command_queue.enqueue_write_shards(mesh_buffer, {write_transfer}, /*blocking=*/false);

    constexpr uint64_t readback_chunk_size = uint64_t{1} << 30;
    std::vector<uint32_t> readback(readback_chunk_size / sizeof(uint32_t));
    for (uint64_t chunk_offset = 0; chunk_offset < buffer_size; chunk_offset += readback_chunk_size) {
        const uint64_t chunk_size = std::min(readback_chunk_size, buffer_size - chunk_offset);
        const auto read_transfer = distributed::ShardDataTransfer{coord}
                                       .host_data(readback.data())
                                       .region(BufferRegion(chunk_offset, chunk_size));
        command_queue.enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);
        const uint32_t* chunk_begin = source->data() + (chunk_offset / sizeof(uint32_t));
        const uint32_t* chunk_end = chunk_begin + (chunk_size / sizeof(uint32_t));
        const auto [src_mismatch, dst_mismatch] = std::mismatch(chunk_begin, chunk_end, readback.begin());
        ASSERT_EQ(src_mismatch, chunk_end)
            << "first mismatch at word " << (src_mismatch - source->data()) << " (seed=" << seed
            << "): actual=" << *dst_mismatch << ", expected=" << *src_mismatch;
    }
}

// Regression test for remote pinned H2D relays. The extra CQ1 write adds remote traffic while CQ0 relays a large
// 16-byte-shifted pinned source, making prefetch_h crediting of partially written downstream pages observable.
TEST_F(MeshBufferTest1x2MultiCQ, EnqueueWriteShardsWithRemotePinnedMemoryAndAlignmentPrefix) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }

    constexpr uint32_t page_size_bytes = 4096;
    constexpr uint32_t pages_per_device = 128256;
    constexpr uint32_t bytes_per_device = pages_per_device * page_size_bytes;
    constexpr size_t aligned_byte_shift = 16;

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = page_size_bytes, .buffer_type = BufferType::DRAM, .bottom_up = true};
    ReplicatedBufferConfig global_buffer_config{.size = bytes_per_device};
    auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());
    auto traffic_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    constexpr int device_read_align{64};
    ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
        << "Source vector alignment must be a multiple of PCIE read alignment: "
        << hal.get_read_alignment(HalMemType::HOST);
    ASSERT_EQ(aligned_byte_shift % hal.get_alignment(HalMemType::L1), 0u)
        << "Alignment prefix must preserve L1 alignment for pinned relay";

    using AlignedByteVector = std::vector<uint8_t, ttsl::aligned_allocator<uint8_t, device_read_align>>;
    const MeshCoordinate remote_coord(0, 1);
    std::vector<std::shared_ptr<AlignedByteVector>> source_storage;
    std::vector<HostBuffer> source_host_buffers;
    std::vector<std::shared_ptr<tt_metal::experimental::PinnedMemory>> pinned_sources;
    std::vector<distributed::ShardDataTransfer> local_writes;
    std::optional<distributed::ShardDataTransfer> remote_write;
    std::optional<size_t> remote_source_index;
    const MeshCoordinateRange coord_range(mesh_device_->shape());
    const std::vector<MeshCoordinate> coords(coord_range.begin(), coord_range.end());
    source_storage.reserve(coords.size());
    source_host_buffers.reserve(coords.size());
    pinned_sources.reserve(coords.size());
    local_writes.reserve(coords.size());

    for (size_t coord_idx = 0; coord_idx < coords.size(); ++coord_idx) {
        const auto& coord = coords[coord_idx];
        auto src = std::make_shared<AlignedByteVector>(bytes_per_device + aligned_byte_shift, 0);
        uint8_t* src_shifted = src->data() + aligned_byte_shift;
        for (uint32_t i = 0; i < bytes_per_device; ++i) {
            src_shifted[i] = static_cast<uint8_t>((i * 131 + (i / page_size_bytes) + 17 * coord_idx + 0x5a) & 0xff);
        }

        source_storage.push_back(src);
        source_host_buffers.emplace_back(ttsl::Span<uint8_t>(src_shifted, bytes_per_device), MemoryPin(src));
        pinned_sources.push_back(tt_metal::experimental::PinnedMemory::Create(
            *mesh_device_,
            MeshCoordinateRangeSet(MeshCoordinateRange(coord, coord)),
            source_host_buffers.back(),
            /*map_to_noc=*/true));
        ASSERT_TRUE(pinned_sources.back());

        if (coord == remote_coord) {
            const auto target_device_id = mesh_buffer->get_device_buffer(remote_coord)->device()->id();
            auto noc_addr = pinned_sources.back()->get_noc_addr(target_device_id);
            ASSERT_TRUE(noc_addr.has_value());
            if (noc_addr->device_id == target_device_id) {
                GTEST_SKIP() << "Pinned source is local to target device; remote relay path is not exercised";
                return;
            }
            remote_source_index = coord_idx;
        }

        auto write_transfer = distributed::ShardDataTransfer{coord}
                                  .host_data(static_cast<void*>(src_shifted))
                                  .region(BufferRegion(0, bytes_per_device));
        tt_metal::experimental::ShardDataTransferSetPinnedMemory(write_transfer, pinned_sources.back());
        if (coord == remote_coord) {
            remote_write = std::move(write_transfer);
        } else {
            local_writes.push_back(std::move(write_transfer));
        }
    }
    ASSERT_TRUE(remote_source_index.has_value());

    auto traffic_src = std::make_shared<AlignedByteVector>(bytes_per_device, 0);
    for (uint32_t i = 0; i < bytes_per_device; ++i) {
        (*traffic_src)[i] = static_cast<uint8_t>((i * 29 + (i / page_size_bytes) + 0xa5) & 0xff);
    }
    auto traffic_write = distributed::ShardDataTransfer{remote_coord}
                             .host_data(static_cast<void*>(traffic_src->data()))
                             .region(BufferRegion(0, bytes_per_device));
    auto& traffic_cq = mesh_device_->mesh_command_queue(1);
    traffic_cq.enqueue_write_shards(traffic_buffer, {traffic_write}, /*blocking=*/false);

    // The payload is larger than the issue queue, so CommandQueueTraffic can't tell the paths apart. Count events
    // instead: a non-blocking write records a barrier event when one of its transfers took the pinned path. Other
    // events, such as the ones host transfer stats record around a write, don't depend on the path, so compare with a
    // copy-path write of one page to the same shard. The remote transfer goes in a call of its own, so a pinned local
    // transfer can't record the barrier for it.
    auto& cq = mesh_device_->mesh_command_queue(0);
    // Event ids that `enqueue` used, not counting the two recorded around it.
    auto events_used_by = [&cq](const auto& enqueue) {
        const uint32_t event_id_before = cq.enqueue_record_event().impl().id();
        enqueue();
        return cq.enqueue_record_event().impl().id() - event_id_before - 1;
    };
    AlignedByteVector copy_src(page_size_bytes, 0);
    auto copy_write = distributed::ShardDataTransfer{remote_coord}
                          .host_data(static_cast<void*>(copy_src.data()))
                          .region(BufferRegion(0, page_size_bytes));
    const uint32_t copy_events =
        events_used_by([&] { cq.enqueue_write_shards(mesh_buffer, {copy_write}, /*blocking=*/false); });
    cq.enqueue_write_shards(mesh_buffer, local_writes, /*blocking=*/false);
    const uint32_t remote_events =
        events_used_by([&] { cq.enqueue_write_shards(mesh_buffer, {*remote_write}, /*blocking=*/false); });
    EXPECT_EQ(remote_events, copy_events + 1) << "the remote write recorded no barrier event for its pinned memory";

    AlignedByteVector dst(bytes_per_device, 0);
    auto read_transfer = distributed::ShardDataTransfer{remote_coord}
                             .host_data(static_cast<void*>(dst.data()))
                             .region(BufferRegion(0, bytes_per_device));
    mesh_device_->mesh_command_queue(0).enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);
    traffic_cq.finish();

    const uint8_t* src_shifted = source_storage.at(remote_source_index.value())->data() + aligned_byte_shift;
    auto mismatch = std::mismatch(src_shifted, src_shifted + bytes_per_device, dst.data());
    if (mismatch.first != src_shifted + bytes_per_device) {
        const size_t offset = static_cast<size_t>(mismatch.first - src_shifted);
        FAIL() << "Remote pinned H2D readback mismatch at byte offset " << offset
               << " expected=" << static_cast<uint32_t>(*mismatch.first)
               << " actual=" << static_cast<uint32_t>(*mismatch.second);
    }
}

TEST_F(MeshBufferTestSuite, EnqueueWriteShardsWithPinnedMemoryFullRangeUnaligned) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);

    // Use a replicated mesh buffer so per-device buffers are interleaved (not sharded)
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    // Make the buffer multiple tiles to exercise multi-page transfers
    const uint32_t tiles_per_device = 128;
    const uint32_t bytes_per_device = tiles_per_device * single_tile_size;

    for (const size_t aligned_byte_shift : {4, 16}) {
        log_info(
            tt::LogTest, "Testing writing from pinned memory to shard with aligned byte shift {}", aligned_byte_shift);

        ReplicatedBufferConfig global_buffer_config{.size = bytes_per_device};
        auto mesh_buffer = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

        const auto& hal = tt::tt_metal::MetalContext::instance().hal();
        constexpr int device_read_align{64};
        ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
            << "Source vector alignment must be equal to PCIE read alignment: "
            << hal.get_read_alignment(HalMemType::HOST) << std::endl;
        // How many words to shift the source buffer by to get it to start an unaligned word
        ASSERT_EQ(aligned_byte_shift % sizeof(uint32_t), 0u);
        const size_t unaligned_word_shift = aligned_byte_shift / sizeof(uint32_t);
        const size_t num_words = (bytes_per_device / sizeof(uint32_t));
        // Prepare write source buffer and pin the entire destination range for the target shard
        auto src = std::make_shared<std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>>(
            num_words + unaligned_word_shift, 0);

        uint32_t* src_unaligned = src->data() + unaligned_word_shift;
        std::iota(src_unaligned, src_unaligned + num_words, 0);

        // Create a copy of the source vector to make it easy to verify with the destination vector.
        std::vector<uint32_t> src_vector(src_unaligned, src_unaligned + num_words);
        // Create HostBuffer on top of src
        HostBuffer host_buffer(ttsl::Span<uint32_t>(src_unaligned, num_words), MemoryPin(src));
        std::vector<uint32_t> dst(num_words, 0);

        distributed::MeshCoordinateRange coord_range(mesh_device_->shape());
        auto pinned_shared = tt_metal::experimental::PinnedMemory::Create(
            *mesh_device_,
            MeshCoordinateRangeSet(coord_range),
            host_buffer,
            /*map_to_noc=*/true);
        ASSERT_TRUE(pinned_shared);
        for (auto coord : coord_range) {
            log_info(tt::LogTest, "Testing writing from pinned memory to shard at coord {}", coord);
            auto distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
            distributed_host_buffer.emplace_shard(coord, [&host_buffer]() { return host_buffer; });
            CommandQueueTraffic traffic(*mesh_device_, coord, mesh_device_->mesh_command_queue(0));
            mesh_device_->mesh_command_queue(0).enqueue_write(mesh_buffer, distributed_host_buffer, /*blocking=*/false);
            if (aligned_byte_shift % 16 == 0) {
                // Pinned memory should have been used.
                EXPECT_LT(traffic.issue_bytes(), bytes_per_device) << "the write went through the issue queue";
            }

            // Read back via hugepage
            std::fill(dst.begin(), dst.end(), 0);
            auto read_transfer = distributed::ShardDataTransfer{coord}
                                     .host_data(static_cast<void*>(dst.data()))
                                     .region(BufferRegion(0, bytes_per_device));
            mesh_device_->mesh_command_queue(0).enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);
            EXPECT_EQ(src_vector, dst);
        }
    }
}

// Slow dispatch writes a shard with a pin attached synchronously. Page writes large enough for DMA read straight from
// the pinned pages, smaller ones go over MMIO, and pages outside the pinned range go through the driver's bounce
// buffer. Each case overwrites the source as soon as the write returns, so a write that still read host memory
// afterwards would read back the overwrite.
TEST_F(SlowDispatchMeshBufferTest, WriteShardFromPinnedHostMemory) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }
    const uint32_t dma_min_bytes =
        tt::tt_metal::MetalContext::instance().hal().get_dma_write_min_bytes(tt::umd::IoOrdering::Relaxed);
    if (dma_min_bytes == UINT32_MAX) {
        GTEST_SKIP() << "This architecture has no DMA writes";
    }

    struct Case {
        const char* name;
        uint32_t page_size;
        bool pin_whole_source;
    };
    const std::vector<Case> cases = {
        {"DMA from pinned pages", dma_min_bytes, true},
        {"MMIO", 2048, true},
        {"DMA from bounce buffer past the pinned range", dma_min_bytes, false},
    };

    constexpr int device_read_align = 64;
    // The source starts this far into its allocation, so it starts partway into the pinned mapping's first page.
    constexpr size_t source_offset_words = 16;
    constexpr uint32_t pages = 8;
    const MeshCoordinate coord(0, 0);
    auto& cq = mesh_device_->mesh_command_queue(0);

    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        const uint32_t bytes = pages * c.page_size;
        const size_t words = bytes / sizeof(uint32_t);
        DeviceLocalBufferConfig per_device_buffer_config{
            .page_size = c.page_size, .buffer_type = BufferType::DRAM, .bottom_up = true};
        auto mesh_buffer =
            MeshBuffer::create(ReplicatedBufferConfig{.size = bytes}, per_device_buffer_config, mesh_device_.get());

        auto src = std::make_shared<std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>>(
            words + source_offset_words, 0);
        uint32_t* data = src->data() + source_offset_words;
        std::iota(data, data + words, c.page_size);
        const std::vector<uint32_t> expected(data, data + words);

        const size_t pinned_words = c.pin_whole_source ? words : words / 2;
        HostBuffer pinned_part(ttsl::Span<uint32_t>(data, pinned_words), MemoryPin(src));
        auto pinned = tt_metal::experimental::PinnedMemory::Create(
            *mesh_device_, MeshCoordinateRangeSet(MeshCoordinateRange(coord, coord)), pinned_part, /*map_to_noc=*/true);
        ASSERT_TRUE(pinned);

        auto write_transfer =
            distributed::ShardDataTransfer{coord}.host_data(static_cast<void*>(data)).region(BufferRegion(0, bytes));
        tt_metal::experimental::ShardDataTransferSetPinnedMemory(write_transfer, pinned);
        cq.enqueue_write_shards(mesh_buffer, {write_transfer}, /*blocking=*/false);
        std::fill(data, data + words, 0xdeadbeef);

        std::vector<uint32_t> dst(words, 0);
        auto read_transfer =
            distributed::ShardDataTransfer{coord}.host_data(static_cast<void*>(dst.data())).region(BufferRegion(0, bytes));
        cq.enqueue_read_shards({read_transfer}, mesh_buffer, /*blocking=*/true);
        EXPECT_EQ(dst, expected);
    }
}

TEST_F(MeshBufferTestSuite, EnqueueProgramAfterPinnedMemoryWriteRerunsCorrectly) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }

    constexpr CoreCoord logical_core = {0, 0};
    const CoreRangeSet single_core(CoreRange(logical_core, logical_core));
    const MeshCoordinateRange all_devices(mesh_device_->shape());
    const MeshCoordinate test_coord(0, 0);

    const uint32_t single_tile_size = ::tt::tile_size(DataFormat::Float16_b);
    const DeviceLocalBufferConfig tile_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
    const ReplicatedBufferConfig tile_mesh_config{.size = single_tile_size};
    auto input_buffer = MeshBuffer::create(tile_mesh_config, tile_buffer_config, mesh_device_.get());
    auto output_buffer = MeshBuffer::create(tile_mesh_config, tile_buffer_config, mesh_device_.get());

    std::vector<uint16_t> input(single_tile_size / sizeof(uint16_t), 1);
    EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), input_buffer, input, /*blocking=*/true);

    Program program = CreateProgram(*this->mesh_device_);
    auto kernel = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/misc/full_grid_eltwise_device_reuse.cpp",
        single_core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    constexpr uint32_t src0_cb_index = CBIndex::c_0;
    CircularBufferConfig cb_src0_config =
        CircularBufferConfig(single_tile_size, {{src0_cb_index, DataFormat::Float16_b}})
            .set_page_size(src0_cb_index, single_tile_size);
    CreateCircularBuffer(program, single_core, cb_src0_config);

    constexpr uint32_t semaphore_value = 1;
    const uint32_t scaling_sem_idx = CreateSemaphore(program, single_core, semaphore_value);
    constexpr uint32_t first_add_value = 3;
    constexpr uint32_t second_add_value = 7;
    SetRuntimeArgs(
        program,
        kernel,
        logical_core,
        {input_buffer->address(),
         output_buffer->address(),
         0, /* src_bank_id */
         0, /* dst_bank_id */
         first_add_value,
         constants::TILE_HEIGHT,
         constants::TILE_WIDTH,
         scaling_sem_idx,
         constants::TILE_HEIGHT + 1});

    MeshWorkload workload;
    workload.add_program(all_devices, std::move(program));

    auto read_and_check_output = [&](uint16_t expected_value) {
        std::vector<uint16_t> output;
        ReadShard(mesh_device_->mesh_command_queue(0), output, output_buffer, test_coord);
        ASSERT_EQ(output.size(), input.size());
        for (uint16_t value : output) {
            EXPECT_EQ(value, expected_value);
        }
    };

    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), workload, /*blocking=*/true);
    read_and_check_output(input[0] + first_add_value);

    constexpr uint32_t pinned_write_tiles = 512;
    const uint32_t pinned_write_size = pinned_write_tiles * single_tile_size;
    const DeviceLocalBufferConfig pinned_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};
    const ReplicatedBufferConfig pinned_mesh_config{.size = pinned_write_size};
    auto pinned_write_buffer = MeshBuffer::create(pinned_mesh_config, pinned_buffer_config, mesh_device_.get());

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    constexpr int device_read_align = 64;
    ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
        << "Source vector alignment must be a multiple of PCIE read alignment: "
        << hal.get_read_alignment(HalMemType::HOST);
    auto pinned_src = std::make_shared<std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>>(
        pinned_write_size / sizeof(uint32_t), 0);
    std::iota(pinned_src->begin(), pinned_src->end(), 0);
    HostBuffer host_buffer(ttsl::Span<uint32_t>(pinned_src->data(), pinned_src->size()), MemoryPin(pinned_src));
    auto pinned_memory = tt_metal::experimental::PinnedMemory::Create(
        *mesh_device_, MeshCoordinateRangeSet(all_devices), host_buffer, /*map_to_noc=*/true);
    ASSERT_TRUE(pinned_memory);

    auto distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
    distributed_host_buffer.emplace_shard(test_coord, [&host_buffer]() { return host_buffer; });
    mesh_device_->mesh_command_queue(0).enqueue_write(pinned_write_buffer, distributed_host_buffer, /*blocking=*/true);

    auto& program_after_first_run = workload.get_programs().at(all_devices);
    auto& rtas = GetRuntimeArgs(program_after_first_run, kernel);
    rtas[logical_core.x][logical_core.y].at(4) = second_add_value;

    EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), workload, /*blocking=*/true);
    read_and_check_output(input[0] + second_add_value);
}

TEST_F(MeshBufferTestSuite, EnqueueWriteDeviceLocalShardedBufferWithPinnedMemory) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }

    CoreCoord core_grid_size = mesh_device_->compute_with_storage_grid_size();

    // Test configuration - use multiple pages per core and multiple cores to test coalescing
    DeviceLocalShardedBufferTestConfig test_config{
        .num_pages_per_core = {20, 20},
        .num_cores = {core_grid_size.x, core_grid_size.y},
        .page_shape = {1, 2048},  // 2048 bytes per page, L1-aligned
        .mem_config = TensorMemoryLayout::HEIGHT_SHARDED};

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = test_config.page_size(),
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(test_config.shard_parameters(), test_config.mem_config),
        .bottom_up = false};

    uint32_t buf_size = test_config.num_pages() * test_config.page_size();
    ReplicatedBufferConfig global_buffer_config{.size = buf_size};

    auto buf = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    constexpr int device_read_align{64};
    ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
        << "Source vector alignment must be a multiple of PCIE read alignment: "
        << hal.get_read_alignment(HalMemType::HOST);

    // How many words to shift the source buffer by to get it to start 16 bytes unaligned
    constexpr size_t unaligned_word_shift = 4;  // 16 bytes = 4 words
    const size_t num_words = (buf_size / sizeof(uint32_t));

    // Prepare write source buffer and pin it
    auto src = std::make_shared<std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>>(
        num_words + unaligned_word_shift, 0);

    uint32_t* src_unaligned = src->data() + unaligned_word_shift;
    std::iota(src_unaligned, src_unaligned + num_words, 0);

    // Create a copy of the source vector to make it easy to verify with the destination vector
    std::vector<uint32_t> src_vector(src_unaligned, src_unaligned + num_words);

    // Create HostBuffer on top of unaligned src
    HostBuffer host_buffer(ttsl::Span<uint32_t>(src_unaligned, num_words), MemoryPin(src));

    distributed::MeshCoordinateRange coord_range(mesh_device_->shape());
    auto pinned_shared = tt_metal::experimental::PinnedMemory::Create(
        *mesh_device_,
        MeshCoordinateRangeSet(coord_range),
        host_buffer,
        /*map_to_noc=*/true);
    ASSERT_TRUE(pinned_shared);

    for (auto coord : coord_range) {
        log_info(tt::LogTest, "Testing writing from pinned memory to sharded buffer at coord {}", coord);

        // Write using pinned memory
        auto distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
        std::function<HostBuffer()> produce_buffer = [&host_buffer]() { return host_buffer; };
        distributed_host_buffer.emplace_shard(coord, produce_buffer);
        CommandQueueTraffic traffic(*mesh_device_, coord, mesh_device_->mesh_command_queue(0));
        mesh_device_->mesh_command_queue(0).enqueue_write(buf, distributed_host_buffer, /*blocking=*/false);
        EXPECT_LT(traffic.issue_bytes(), buf_size) << "the write went through the issue queue";

        // Read back and verify
        std::vector<uint32_t> dst_vec = {};
        ReadShard(mesh_device_->mesh_command_queue(0), dst_vec, buf, coord);
        ASSERT_EQ(dst_vec.size(), src_vector.size());
        EXPECT_EQ(dst_vec, src_vector);
    }
}

// Regression coverage for packed pinned writes to sharded buffers with multiple host ranges per core. Each range is
// relayed through one contiguous scratch stream before the NoC writes fan out to L1, so the PCIe padding for later
// ranges must be computed relative to the current scratch stream offset. This uses a host pointer shifted by 16 bytes:
// it is still L1-aligned for the destination writes, but it is not PCIe-read-aligned. If each range is padded
// independently instead of stream-relative, data after the first range is written with the wrong byte offset.
TEST_F(MeshBufferTestSuite, EnqueueWriteDeviceLocalWidthShardedBufferWithPinnedMemoryAndMisalignedRanges) {
    if (!tt_metal::experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        return;
    }

    CoreCoord core_grid_size = mesh_device_->compute_with_storage_grid_size();
    DeviceLocalShardedBufferTestConfig test_config{
        .num_pages_per_core = {8, 8},
        .num_cores = {core_grid_size.x, core_grid_size.y},
        .page_shape = {1, 2048},
        .mem_config = TensorMemoryLayout::WIDTH_SHARDED};

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = test_config.page_size(),
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(test_config.shard_parameters(), test_config.mem_config),
        .bottom_up = false};

    const uint32_t buf_size = test_config.num_pages() * test_config.page_size();
    auto buf =
        MeshBuffer::create(ReplicatedBufferConfig{.size = buf_size}, per_device_buffer_config, mesh_device_.get());

    const auto mapping = buf->get_device_buffer(MeshCoordinate(0, 0))->get_buffer_page_mapping();
    const bool has_multi_range_core = std::any_of(
        mapping->core_page_mappings.begin(), mapping->core_page_mappings.end(), [](const auto& core_mappings) {
            return std::any_of(core_mappings.begin(), core_mappings.end(), [](const BufferCorePageMapping& mapping) {
                return mapping.host_ranges.size() > 1;
            });
        });
    ASSERT_TRUE(has_multi_range_core) << "Test must exercise packed pinned writes with multiple host ranges per core";

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    constexpr int device_read_align{64};
    ASSERT_TRUE(device_read_align % hal.get_read_alignment(HalMemType::HOST) == 0)
        << "Source vector alignment must be a multiple of PCIE read alignment: "
        << hal.get_read_alignment(HalMemType::HOST);

    constexpr size_t source_byte_shift = 16;
    static_assert(source_byte_shift % sizeof(uint32_t) == 0);
    ASSERT_EQ(source_byte_shift % hal.get_alignment(HalMemType::L1), 0u);
    ASSERT_NE(source_byte_shift % hal.get_read_alignment(HalMemType::HOST), 0u);
    const size_t source_word_shift = source_byte_shift / sizeof(uint32_t);
    const size_t num_words = buf_size / sizeof(uint32_t);

    auto src = std::make_shared<std::vector<uint32_t, ttsl::aligned_allocator<uint32_t, device_read_align>>>(
        num_words + source_word_shift, 0);
    uint32_t* src_shifted = src->data() + source_word_shift;
    std::iota(src_shifted, src_shifted + num_words, 0);

    std::vector<uint32_t> expected(src_shifted, src_shifted + num_words);
    HostBuffer host_buffer(ttsl::Span<uint32_t>(src_shifted, num_words), MemoryPin(src));

    const MeshCoordinate coord = *MeshCoordinateRange(mesh_device_->shape()).begin();
    auto pinned_shared = tt_metal::experimental::PinnedMemory::Create(
        *mesh_device_,
        MeshCoordinateRangeSet(MeshCoordinateRange(coord, coord)),
        host_buffer,
        /*map_to_noc=*/true);
    ASSERT_TRUE(pinned_shared);

    auto distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
    distributed_host_buffer.emplace_shard(coord, [&host_buffer]() { return host_buffer; });
    tt::tt_metal::test::HostTransferStatsScope transfer_stats;
    CommandQueueTraffic traffic(*mesh_device_, coord, mesh_device_->mesh_command_queue(0));
    mesh_device_->mesh_command_queue(0).enqueue_write(buf, distributed_host_buffer, /*blocking=*/false);
    EXPECT_LT(traffic.issue_bytes(), buf_size) << "the write went through the issue queue";

    std::vector<uint32_t> dst;
    ReadShard(mesh_device_->mesh_command_queue(0), dst, buf, coord);
    ASSERT_EQ(dst.size(), expected.size());
    EXPECT_EQ(dst, expected);

    // The pinned write's interval closes once the device has read the host memory, not when the command is issued.
    Finish(mesh_device_->mesh_command_queue(0));
    if (tt::tt_metal::test::buffer_transfers_recorded()) {
        const auto writes = transfer_stats.totals(tt::tt_metal::test::buffer_write_category());
        EXPECT_EQ(writes.bytes, buf_size);
        EXPECT_GT(writes.busy, HostTransferStats::Clock::duration::zero());
    }
}

TEST_F(MeshBufferTestSuite, EnqueueWriteDeviceLocalShardedBufferWithCoreFilter) {
    CoreCoord core_grid_size = mesh_device_->compute_with_storage_grid_size();
    DeviceLocalShardedBufferTestConfig test_config{
        .num_pages_per_core = {2, 2},
        .num_cores = {core_grid_size.x, core_grid_size.y},
        .page_shape = {1, 1024},
        .mem_config = TensorMemoryLayout::HEIGHT_SHARDED};

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = test_config.page_size(),
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(test_config.shard_parameters(), test_config.mem_config),
        .bottom_up = false};

    uint32_t buf_size = test_config.num_pages() * test_config.page_size();
    ReplicatedBufferConfig global_buffer_config{.size = buf_size};

    auto buf = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());
    distributed::MeshCoordinate coord(0, 0);

    constexpr uint32_t k_sentinel = 0x33333333u;
    constexpr uint32_t k_new = 0x44444444u;
    const uint32_t num_u32 = buf_size / sizeof(uint32_t);
    std::vector<uint32_t> sentinel_vec(num_u32, k_sentinel);
    WriteShard(mesh_device_->mesh_command_queue(0), buf, sentinel_vec, coord, /*blocking=*/true);

    std::vector<uint32_t> newest(num_u32, k_new);
    CoreRangeSet filter(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0)));
    DistributedHostBuffer distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
    distributed_host_buffer.emplace_shard(coord, [newest]() { return HostBuffer(newest); });
    {
        tt::tt_metal::test::HostTransferStatsScope transfer_stats;
        tt::tt_metal::experimental::core_subset_write::enqueue_write(
            mesh_device_->mesh_command_queue(0), *buf, distributed_host_buffer, /*blocking=*/true, filter);
        Finish(mesh_device_->mesh_command_queue(0));
        if (tt::tt_metal::test::buffer_transfers_recorded()) {
            // Only the filtered core's pages count as written.
            const auto& pages_per_core = test_config.num_pages_per_core;
            EXPECT_EQ(
                transfer_stats.totals(tt::tt_metal::test::buffer_write_category()).bytes,
                pages_per_core.height() * pages_per_core.width() * test_config.page_size());
        }
    }

    std::vector<uint32_t> dst_vec;
    ReadShard(mesh_device_->mesh_command_queue(0), dst_vec, buf, coord);
    Buffer& shard = *buf->get_device_buffer(coord);
    auto expected =
        expected_shard_host_layout_after_filtered_write(shard, test_config.page_size(), k_sentinel, k_new, filter);
    ASSERT_EQ(dst_vec.size(), expected.size());
    EXPECT_EQ(dst_vec, expected);
}

TEST_F(MeshBufferTestSuite, EnqueueWriteWithNullFilterIsEquivalent) {
    CoreCoord core_grid_size = mesh_device_->compute_with_storage_grid_size();
    DeviceLocalShardedBufferTestConfig test_config{
        .num_pages_per_core = {2, 2},
        .num_cores = {core_grid_size.x, core_grid_size.y},
        .page_shape = {1, 1024},
        .mem_config = TensorMemoryLayout::HEIGHT_SHARDED};

    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = test_config.page_size(),
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(test_config.shard_parameters(), test_config.mem_config),
        .bottom_up = false};

    uint32_t buf_size = test_config.num_pages() * test_config.page_size();
    ReplicatedBufferConfig global_buffer_config{.size = buf_size};

    auto buf_explicit = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());
    auto buf_default = MeshBuffer::create(global_buffer_config, per_device_buffer_config, mesh_device_.get());
    distributed::MeshCoordinate coord(0, 0);

    const uint32_t num_u32 = buf_size / sizeof(uint32_t);
    std::vector<uint32_t> src_vec(num_u32);
    std::iota(src_vec.begin(), src_vec.end(), 0u);

    DistributedHostBuffer dhb_a = DistributedHostBuffer::create(mesh_device_->shape());
    dhb_a.emplace_shard(coord, [src_vec]() { return HostBuffer(src_vec); });
    mesh_device_->mesh_command_queue(0).enqueue_write(buf_explicit, dhb_a, /*blocking=*/true);

    DistributedHostBuffer dhb_b = DistributedHostBuffer::create(mesh_device_->shape());
    dhb_b.emplace_shard(coord, [src_vec]() { return HostBuffer(src_vec); });
    mesh_device_->mesh_command_queue(0).enqueue_write(buf_default, dhb_b, /*blocking=*/true);

    std::vector<uint32_t> out_a;
    std::vector<uint32_t> out_b;
    ReadShard(mesh_device_->mesh_command_queue(0), out_a, buf_explicit, coord);
    ReadShard(mesh_device_->mesh_command_queue(0), out_b, buf_default, coord);
    EXPECT_EQ(out_a, out_b);
    EXPECT_EQ(out_a, src_vec);
}

TEST_F(MeshBufferTestSuite, HostTransferStatsCountShardWritesAndReads) {
    if (!tt::tt_metal::test::buffer_transfers_recorded()) {
        GTEST_SKIP() << "Buffer transfers are not recorded on this target";
    }
    const uint32_t buf_size = 64 * 1024;
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = 2048, .buffer_type = BufferType::DRAM, .bottom_up = false};
    auto buf =
        MeshBuffer::create(ReplicatedBufferConfig{.size = buf_size}, per_device_buffer_config, mesh_device_.get());
    const MeshCoordinate coord = *MeshCoordinateRange(mesh_device_->shape()).begin();
    if (!mesh_device_->impl().is_local(coord)) {
        GTEST_SKIP() << "The first shard is not on this host";
    }
    std::vector<uint32_t> src(buf_size / sizeof(uint32_t));
    std::iota(src.begin(), src.end(), 0);

    tt::tt_metal::test::HostTransferStatsScope transfer_stats;
    WriteShard(mesh_device_->mesh_command_queue(0), buf, src, coord, /*blocking=*/false);
    std::vector<uint32_t> dst;
    ReadShard(mesh_device_->mesh_command_queue(0), dst, buf, coord);
    EXPECT_EQ(dst, src);
    Finish(mesh_device_->mesh_command_queue(0));

    const auto writes = transfer_stats.totals(tt::tt_metal::test::buffer_write_category());
    EXPECT_EQ(writes.bytes, buf_size);
    EXPECT_EQ(writes.transfers, 1u);
    EXPECT_GT(writes.busy, HostTransferStats::Clock::duration::zero());
    const auto reads = transfer_stats.totals(tt::tt_metal::test::buffer_read_category());
    EXPECT_EQ(reads.bytes, buf_size);
    EXPECT_EQ(reads.transfers, 1u);
    EXPECT_GT(reads.busy, HostTransferStats::Clock::duration::zero());
}

TEST_F(MeshBufferTestSuite, HostTransferStatsCountReplicatedMeshBufferWrite) {
    if (!tt::tt_metal::test::buffer_transfers_recorded()) {
        GTEST_SKIP() << "Buffer transfers are not recorded on this target";
    }
    const uint32_t buf_size = 32 * 1024;
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};
    auto buf =
        MeshBuffer::create(ReplicatedBufferConfig{.size = buf_size}, per_device_buffer_config, mesh_device_.get());
    std::vector<uint32_t> src(buf_size / sizeof(uint32_t), 7);
    uint64_t num_local_devices = 0;
    for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
        num_local_devices += mesh_device_->impl().is_local(coord) ? 1 : 0;
    }

    tt::tt_metal::test::HostTransferStatsScope transfer_stats;
    EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), buf, src, /*blocking=*/true);
    Finish(mesh_device_->mesh_command_queue(0));

    EXPECT_EQ(transfer_stats.totals(tt::tt_metal::test::buffer_write_category()).bytes, buf_size * num_local_devices);
}

TEST_F(MeshBufferTestSuite, HostTransferStatsCountShardedMeshBufferWriteAndRead) {
    if (!tt::tt_metal::test::buffer_transfers_recorded()) {
        GTEST_SKIP() << "Buffer transfers are not recorded on this target";
    }
    for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
        if (!mesh_device_->impl().is_local(coord)) {
            GTEST_SKIP() << "Expected byte counts assume every shard is on this host";
        }
    }
    const uint32_t shard_w = 1024;
    const Shape2D global_buffer_shape{mesh_device_->num_rows(), shard_w * mesh_device_->num_cols()};
    const uint32_t global_size = global_buffer_shape.height() * global_buffer_shape.width() * sizeof(uint32_t);
    const DeviceLocalBufferConfig per_device_config{
        .page_size = shard_w * sizeof(uint32_t), .buffer_type = BufferType::DRAM, .bottom_up = false};
    const ShardedBufferConfig sharded_config{
        .global_size = global_size,
        .global_buffer_shape = global_buffer_shape,
        .shard_shape = {1, shard_w},
        .shard_orientation = ShardOrientation::ROW_MAJOR,
    };
    auto buf = MeshBuffer::create(sharded_config, per_device_config, mesh_device_.get());
    std::vector<uint32_t> src(global_buffer_shape.height() * global_buffer_shape.width());
    std::iota(src.begin(), src.end(), 0);

    tt::tt_metal::test::HostTransferStatsScope transfer_stats;
    EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), buf, src);
    std::vector<uint32_t> dst;
    EnqueueReadMeshBuffer(mesh_device_->mesh_command_queue(0), dst, buf);
    EXPECT_EQ(dst, src);
    Finish(mesh_device_->mesh_command_queue(0));

    EXPECT_EQ(transfer_stats.totals(tt::tt_metal::test::buffer_write_category()).bytes, global_size);
    EXPECT_EQ(transfer_stats.totals(tt::tt_metal::test::buffer_read_category()).bytes, global_size);
}

TEST_F(MeshBufferTestSuite, HostTransferStatsRecordNothingWhileOff) {
    const uint32_t buf_size = 8 * 1024;
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = 1024, .buffer_type = BufferType::DRAM, .bottom_up = false};
    auto buf =
        MeshBuffer::create(ReplicatedBufferConfig{.size = buf_size}, per_device_buffer_config, mesh_device_.get());
    const MeshCoordinate coord = *MeshCoordinateRange(mesh_device_->shape()).begin();
    std::vector<uint32_t> src(buf_size / sizeof(uint32_t), 3);

    auto& stats = MetalContext::instance().host_transfer_stats();
    const bool was_enabled = stats.enabled();
    stats.reset();
    stats.set_enabled(false);
    WriteShard(mesh_device_->mesh_command_queue(0), buf, src, coord, /*blocking=*/true);
    std::vector<uint32_t> dst;
    ReadShard(mesh_device_->mesh_command_queue(0), dst, buf, coord);
    Finish(mesh_device_->mesh_command_queue(0));
    stats.set_enabled(was_enabled);

    EXPECT_EQ(dst, src);
    EXPECT_TRUE(stats.summary_rows().empty());
}

// On a single host all coords are local, so this test exercises the SD sharded buffer
// write/read path but does not trigger the remote-coord crash directly. For that,
// run with TT_MESH_ID=0 TT_MESH_HOST_RANK=0 on T3K with the dual-host mesh descriptor.
class SDMeshBufferFixture : public ::testing::Test {
protected:
    void SetUp() override {
        if (!getenv("TT_METAL_SLOW_DISPATCH_MODE")) {
            GTEST_SKIP() << "Requires TT_METAL_SLOW_DISPATCH_MODE=1";
        }
        const auto system_shape = MetalContext::instance().get_system_mesh().shape();
        mesh_device_ = MeshDevice::create(
            MeshDeviceConfig(system_shape), DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, DispatchCoreConfig{});
    }

    void TearDown() override {
        if (mesh_device_) {
            mesh_device_->close();
            mesh_device_.reset();
        }
    }

    std::shared_ptr<MeshDevice> mesh_device_;
};

TEST_F(SDMeshBufferFixture, ShardedBufferWriteReadRoundtrip) {
    const uint32_t num_rows = mesh_device_->num_rows();
    const uint32_t num_cols = mesh_device_->num_cols();
    const uint32_t shard_w = 1024;

    const Shape2D global_buffer_shape{num_rows, shard_w * num_cols};
    const uint32_t global_size = global_buffer_shape.height() * global_buffer_shape.width() * sizeof(uint32_t);

    const DeviceLocalBufferConfig per_device_config{
        .page_size = shard_w * sizeof(uint32_t), .buffer_type = BufferType::DRAM, .bottom_up = false};

    const ShardedBufferConfig sharded_config{
        .global_size = global_size,
        .global_buffer_shape = global_buffer_shape,
        .shard_shape = {1, shard_w},
        .shard_orientation = ShardOrientation::ROW_MAJOR,
    };

    auto mesh_buffer = MeshBuffer::create(sharded_config, per_device_config, mesh_device_.get());

    std::vector<uint32_t> src(global_buffer_shape.height() * global_buffer_shape.width());
    std::iota(src.begin(), src.end(), 0);

    EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), mesh_buffer, src);

    std::vector<uint32_t> dst;
    EnqueueReadMeshBuffer(mesh_device_->mesh_command_queue(0), dst, mesh_buffer);

    EXPECT_EQ(dst, src);
}

TEST_F(SDMeshBufferFixture, HostTransferStatsCountWritesAndReads) {
    if (!tt::tt_metal::test::buffer_transfers_recorded()) {
        GTEST_SKIP() << "Buffer transfers are not recorded on this target";
    }
    const uint32_t shard_w = 1024;
    const Shape2D global_buffer_shape{mesh_device_->num_rows(), shard_w * mesh_device_->num_cols()};
    const uint32_t global_size = global_buffer_shape.height() * global_buffer_shape.width() * sizeof(uint32_t);
    const DeviceLocalBufferConfig per_device_config{
        .page_size = shard_w * sizeof(uint32_t), .buffer_type = BufferType::DRAM, .bottom_up = false};
    const ShardedBufferConfig sharded_config{
        .global_size = global_size,
        .global_buffer_shape = global_buffer_shape,
        .shard_shape = {1, shard_w},
        .shard_orientation = ShardOrientation::ROW_MAJOR,
    };
    auto mesh_buffer = MeshBuffer::create(sharded_config, per_device_config, mesh_device_.get());
    std::vector<uint32_t> src(global_buffer_shape.height() * global_buffer_shape.width());
    std::iota(src.begin(), src.end(), 0);

    tt::tt_metal::test::HostTransferStatsScope transfer_stats;
    EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), mesh_buffer, src);
    std::vector<uint32_t> dst;
    EnqueueReadMeshBuffer(mesh_device_->mesh_command_queue(0), dst, mesh_buffer);
    EXPECT_EQ(dst, src);

    // Slow dispatch transfers are done when the call returns, and each shard is one transfer.
    const auto writes = transfer_stats.totals(HostTransferCategory::BufferWriteSlowDispatch);
    EXPECT_EQ(writes.bytes, global_size);
    EXPECT_EQ(writes.transfers, mesh_device_->num_devices());
    EXPECT_GT(writes.busy, HostTransferStats::Clock::duration::zero());
    const auto reads = transfer_stats.totals(HostTransferCategory::BufferReadSlowDispatch);
    EXPECT_EQ(reads.bytes, global_size);
    EXPECT_EQ(reads.transfers, mesh_device_->num_devices());
    EXPECT_GT(reads.busy, HostTransferStats::Clock::duration::zero());
}

TEST_F(SDMeshBufferFixture, HostTransferStatsCountOnlyCoreFilteredPages) {
    if (!tt::tt_metal::test::buffer_transfers_recorded()) {
        GTEST_SKIP() << "Buffer transfers are not recorded on this target";
    }
    CoreCoord core_grid_size = mesh_device_->compute_with_storage_grid_size();
    DeviceLocalShardedBufferTestConfig test_config{
        .num_pages_per_core = {2, 2},
        .num_cores = {core_grid_size.x, core_grid_size.y},
        .page_shape = {1, 1024},
        .mem_config = TensorMemoryLayout::HEIGHT_SHARDED};
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = test_config.page_size(),
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(test_config.shard_parameters(), test_config.mem_config),
        .bottom_up = false};
    const uint32_t buf_size = test_config.num_pages() * test_config.page_size();
    auto buf =
        MeshBuffer::create(ReplicatedBufferConfig{.size = buf_size}, per_device_buffer_config, mesh_device_.get());
    const MeshCoordinate coord(0, 0);
    std::vector<uint32_t> src(buf_size / sizeof(uint32_t), 0x55555555u);
    DistributedHostBuffer distributed_host_buffer = DistributedHostBuffer::create(mesh_device_->shape());
    distributed_host_buffer.emplace_shard(coord, [src]() { return HostBuffer(src); });
    CoreRangeSet filter(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0)));

    tt::tt_metal::test::HostTransferStatsScope transfer_stats;
    tt::tt_metal::experimental::core_subset_write::enqueue_write(
        mesh_device_->mesh_command_queue(0), *buf, distributed_host_buffer, /*blocking=*/true, filter);

    const auto& pages_per_core = test_config.num_pages_per_core;
    EXPECT_EQ(
        transfer_stats.totals(HostTransferCategory::BufferWriteSlowDispatch).bytes,
        pages_per_core.height() * pages_per_core.width() * test_config.page_size());
}

}  // namespace
}  // namespace tt::tt_metal::distributed::test
