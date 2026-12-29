// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <limits>
#include <type_traits>
#include <gmock/gmock.h>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include "impl/allocator/l1_banking_allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "impl/buffers/dispatch.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal {
namespace {

using namespace distributed;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

constexpr DeviceAddr kFourGiB = DeviceAddr{1} << 32;

template <typename Architecture>
class BufferAddress64Bit : public test_helpers::MockMeshDeviceFixture<Architecture::value> {
protected:
    DeviceAddr dram_banks() const { return this->mesh_device_->allocator_impl()->get_num_banks(BufferType::DRAM); }

    std::shared_ptr<MeshBuffer> dram_view(DeviceAddr address, DeviceAddr size, DeviceAddr page_size = 4096) {
        return MeshBuffer::create(
            ReplicatedBufferConfig{size}, {.page_size = page_size}, this->mesh_device_.get(), address);
    }
};

using Architectures = ::testing::Types<
    std::integral_constant<tt::ARCH, tt::ARCH::WORMHOLE_B0>,
    std::integral_constant<tt::ARCH, tt::ARCH::BLACKHOLE>,
    std::integral_constant<tt::ARCH, tt::ARCH::QUASAR>>;
TYPED_TEST_SUITE(BufferAddress64Bit, Architectures);

TYPED_TEST(BufferAddress64Bit, OversizedMeshWritePage) {
    const std::shared_ptr<MeshBuffer> buffer = this->dram_view(0, kFourGiB, kFourGiB);
    EXPECT_THAT(
        [&] { this->mesh_device_->mesh_command_queue().enqueue_write_shards(buffer, {}, false); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Page size 4294967296 exceeds")));
}

TYPED_TEST(BufferAddress64Bit, OversizedAlignedWritePage) {
    const std::shared_ptr<MeshBuffer> buffer = this->dram_view(0, kFourGiB - 4, kFourGiB - 4);
    EXPECT_THAT(
        [&] {
            buffer_dispatch::write_to_device_buffer(
                nullptr, *buffer->get_reference_buffer(), 0, {}, CoreType::WORKER, {});
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("Aligned page size 4294967296 exceeds")));
}

TYPED_TEST(BufferAddress64Bit, OversizedAlignedReadPage) {
    const std::shared_ptr<MeshBuffer> buffer = this->dram_view(0, kFourGiB - 4, kFourGiB - 4);
    uint32_t destination = 0;
    const std::vector<ShardDataTransfer> transfers = {ShardDataTransfer{MeshCoordinate{0, 0}}.host_data(&destination)};
    EXPECT_THAT(
        [&] { this->mesh_device_->mesh_command_queue().enqueue_read_shards(transfers, buffer, false); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Aligned page size 4294967296 exceeds")));
}

TYPED_TEST(BufferAddress64Bit, OversizedBankOffset) {
    AllocatorConfig config = this->mesh_device_->allocator_impl()->get_config();
    config.dram_bank_offsets.front() = static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1;
    EXPECT_THAT(
        [&] { L1BankingAllocator allocator(config); },
        ThrowsMessage<std::runtime_error>(HasSubstr("exceeds INT32_MAX")));
}

TYPED_TEST(BufferAddress64Bit, OversizedTraceReservation) {
    AllocatorConfig config = this->mesh_device_->allocator_impl()->get_config();
    config.trace_region_size = config.num_dram_channels * (config.dram_bank_size + 8192);
    EXPECT_THAT(
        [&] { L1BankingAllocator allocator(config); },
        ThrowsMessage<std::runtime_error>(HasSubstr("exceed bank size")));
}

TYPED_TEST(BufferAddress64Bit, ZeroDramBankSize) {
    AllocatorConfig config = this->mesh_device_->allocator_impl()->get_config();
    config.dram_bank_size = 0;
    config.dram_unreserved_base = 4096;
    config.trace_region_size = 0;
    EXPECT_NO_THROW(L1BankingAllocator allocator(config));
}

TYPED_TEST(BufferAddress64Bit, CrossesBankLimit) {
    constexpr DeviceAddr address = 0xFFFF'F000;
    const std::shared_ptr<MeshBuffer> mesh_buffer = this->dram_view(address, 8192 * this->dram_banks());
    Buffer* buffer = mesh_buffer->get_device_buffer(MeshCoordinate{0, 0});
    EXPECT_THROW(mesh_buffer->address(), std::runtime_error);
    EXPECT_EQ(mesh_buffer->address<DeviceAddr>(), address);
    EXPECT_THROW(buffer->address(), std::runtime_error);
    EXPECT_EQ(buffer->address<DeviceAddr>(), address);
    EXPECT_THROW(buffer->impl().view(*buffer, {0, 4096})->address(), std::runtime_error);
}

TYPED_TEST(BufferAddress64Bit, EndsAtBankLimit) {
    constexpr DeviceAddr address = 0xFFFF'F000;
    const std::shared_ptr<MeshBuffer> mesh_buffer = this->dram_view(address, 4096 * this->dram_banks());
    EXPECT_EQ(mesh_buffer->address(), address);
    Buffer* buffer = mesh_buffer->get_reference_buffer();
    EXPECT_EQ(buffer->impl().view(*buffer, {0, 4096})->address(), address);
}

TYPED_TEST(BufferAddress64Bit, ZeroSize) {
    EXPECT_EQ(BufferImpl::create(this->mesh_device_.get(), 0, 0, BufferType::DRAM)->address(), 0u);
    EXPECT_EQ(this->dram_view(0, 0)->address(), 0u);
    EXPECT_THROW(this->dram_view(kFourGiB, 0)->address(), std::runtime_error);
}

TYPED_TEST(BufferAddress64Bit, ShardedDram) {
    const ShardSpecBuffer shard(
        CoreRangeSet(CoreRange({0, 0}, {0, 0})), {64, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1});
    const BufferShardingArgs sharding(shard, TensorMemoryLayout::HEIGHT_SHARDED);
    const std::shared_ptr<Buffer> buffer =
        BufferImpl::create(this->mesh_device_.get(), 0xFFFF'F000, 8192, 4096, BufferType::DRAM, sharding);
    EXPECT_THROW(buffer->address(), std::runtime_error);
}

TYPED_TEST(BufferAddress64Bit, PerCoreL1) {
    if (this->mesh_device_->allocator_impl()->get_config().allocator_mode != AllocatorMode::HYBRID) {
        GTEST_SKIP();
    }
    const ShardSpecBuffer shard(
        CoreRangeSet(CoreRange({0, 0}, {0, 0})), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {1, 1});
    BufferShardingArgs sharding(shard, TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(sharding, true);
    const std::shared_ptr<MeshBuffer> buffer = MeshBuffer::create(
        ReplicatedBufferConfig{2048},
        {.page_size = 2048, .buffer_type = BufferType::L1, .sharding_args = sharding},
        this->mesh_device_.get());
    EXPECT_EQ(buffer->address(), 0u);
}

class AllocationHook : public IGraphHooks {
public:
    bool hook_allocate(const Buffer*) override { return true; }
    bool hook_deallocate(Buffer*) override { return true; }
    bool hook_program(Program*) override { return false; }
    bool hook_write_to_device(const Buffer*) override { return false; }
    bool hook_read_from_device(Buffer*) override { return false; }
    bool hook_write_to_device(const MeshBuffer*) override { return false; }
    bool hook_read_from_device(const MeshBuffer*) override { return false; }
};

TYPED_TEST(BufferAddress64Bit, GraphAllocation) {
    ASSERT_TRUE(GraphTracker::instance().add_hook(std::make_shared<AllocationHook>()));
    struct ResetHook {
        ~ResetHook() { GraphTracker::instance().clear_hook(); }
    } reset_hook;
    const std::shared_ptr<MeshBuffer> buffer = MeshBuffer::create(
        ReplicatedBufferConfig{(kFourGiB + 4096) * this->dram_banks()}, {.page_size = 4096}, this->mesh_device_.get());
    EXPECT_THROW(buffer->address(), std::runtime_error);
    EXPECT_THROW(buffer->get_reference_buffer()->address(), std::runtime_error);
    const std::shared_ptr<MeshBuffer> fitting_buffer =
        MeshBuffer::create(ReplicatedBufferConfig{4096}, {.page_size = 4096}, this->mesh_device_.get());
    EXPECT_EQ(fitting_buffer->address(), 0u);
}

TYPED_TEST(BufferAddress64Bit, Move) {
    const std::shared_ptr<MeshBuffer> source = this->dram_view(kFourGiB, 4096);
    MeshBuffer moved(std::move(*source));
    EXPECT_EQ(source->address(), 0u);
    EXPECT_THROW(moved.address(), std::runtime_error);
    const std::shared_ptr<MeshBuffer> destination = this->dram_view(0, 4096);
    *destination = std::move(moved);
    EXPECT_EQ(moved.address(), 0u);
    EXPECT_THROW(destination->address(), std::runtime_error);
    EXPECT_EQ(destination->address<DeviceAddr>(), kFourGiB);
    MeshBuffer fitting_buffer(std::move(*this->dram_view(4096, 4096)));
    EXPECT_EQ(fitting_buffer.address(), 4096u);
    *destination = std::move(fitting_buffer);
    EXPECT_EQ(destination->address(), 4096u);
}

TYPED_TEST(BufferAddress64Bit, NonDram) {
    const std::shared_ptr<Buffer> buffer = BufferImpl::create(this->mesh_device_.get(), 4096, 4096, BufferType::L1);
    EXPECT_EQ(buffer->address(), buffer->address<DeviceAddr>());
    EXPECT_EQ(
        BufferImpl::create(this->mesh_device_.get(), 4096, 4096, 4096, BufferType::SYSTEM_MEMORY)->address(), 4096u);
}

TYPED_TEST(BufferAddress64Bit, AboveBankLimit) {
    constexpr DeviceAddr address = 0x1'0000'1000;
    const TensorSpec spec(
        Shape{32, 32},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
    const std::shared_ptr<MeshBuffer> mesh_buffer =
        this->dram_view(address, spec.compute_packed_buffer_size_bytes(), spec.compute_page_size_bytes());
    EXPECT_THROW(mesh_buffer->address(), std::runtime_error);
    EXPECT_EQ(mesh_buffer->address<DeviceAddr>(), address);
    const MeshTensor tensor = MeshTensor::from_buffer(std::move(*mesh_buffer), spec);
    EXPECT_THROW(tensor.address(), std::runtime_error);
    EXPECT_EQ(tensor.address<DeviceAddr>(), address);
    const Buffer* buffer = tensor.mesh_buffer().get_device_buffer(MeshCoordinate{0, 0});
    EXPECT_THROW(buffer->address(), std::runtime_error);
    EXPECT_EQ(buffer->address<DeviceAddr>(), address);
    EXPECT_EQ(buffer->page_address(0, 0), address);
}

}  // namespace
}  // namespace tt::tt_metal
