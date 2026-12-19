// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// L1 allocation at caller-given addresses (experimental::addressed_allocation). Needs a device in slow dispatch; the
// fixture opens it with the HYBRID allocator.

#include <algorithm>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <tt-metalium/experimental/addressed_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/allocator_state.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "tests/tt_metal/tt_metal/api/allocator/hybrid_allocator_fixture.hpp"

namespace tt::tt_metal {

namespace {

namespace addressed = experimental::addressed_allocation;
namespace per_core = experimental::per_core_allocation;

using AddressedAllocationTest = HybridAllocatorTest;

constexpr DeviceAddr kPage = HYBRID_TEST_PAGE_SIZE;
const CoreCoord kCore0(0, 0);
const CoreCoord kCore1(1, 0);
const distributed::MeshCoordinate kDevice(0, 0);

// One page per core on kCore0 and kCore1.
BufferShardingArgs two_core_args(bool per_core_allocation) {
    BufferShardingArgs args(
        ShardSpecBuffer(
            CoreRangeSet(CoreRange(kCore0, kCore1)), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    per_core::set_per_core_allocation(args, per_core_allocation);
    return args;
}

// One page on `core` alone.
BufferShardingArgs one_core_args(const CoreCoord& core, bool per_core_allocation) {
    BufferShardingArgs args(
        ShardSpecBuffer(CoreRangeSet(CoreRange(core)), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {1, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    per_core::set_per_core_allocation(args, per_core_allocation);
    return args;
}

std::shared_ptr<Buffer> create(IDevice* device, const BufferShardingArgs& args, uint32_t num_cores) {
    return BufferImpl::create(device, kPage * num_cores, kPage, BufferType::L1, args);
}

// The start of `num_pages` pages of L1 free on every core: where first fit puts them, freed again.
DeviceAddr free_l1(IDevice* device, uint32_t num_pages) {
    BufferShardingArgs args(
        ShardSpecBuffer(
            CoreRangeSet(CoreRange(kCore0, kCore1)),
            {32 * num_pages, 32},
            ShardOrientation::ROW_MAJOR,
            {32, 32},
            {2 * num_pages, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    auto probe = BufferImpl::create(device, 2 * num_pages * kPage, kPage, BufferType::L1, args);
    return probe->address();
}

template <typename F>
std::string error_of(F&& allocate) {
    try {
        allocate();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

}  // namespace

TEST_F(AddressedAllocationTest, LockstepBufferTakesTheGivenAddress) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr address = free_l1(device, 4) + kPage;

    auto args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(args, address);
    auto buffer = create(device, args, 2);

    EXPECT_EQ(buffer->address(), address);
}

TEST_F(AddressedAllocationTest, LockstepRefusesAnOccupiedRangeNamingTheOccupant) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    auto occupant = create(device, two_core_args(/*per_core_allocation=*/false), 2);

    auto args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(args, occupant->address());
    const std::string error = error_of([&] { create(device, args, 2); });

    EXPECT_TRUE(contains(error, fmt::format("buffer {} at [{:#x}", occupant->unique_id(), occupant->address())))
        << error;
}

TEST_F(AddressedAllocationTest, LockstepRefusesARangeAPerCoreBufferOverlaps) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr address = free_l1(device, 4);
    auto occupant_args = one_core_args(kCore1, /*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(occupant_args, {{kCore1, address + kPage}});
    auto occupant = create(device, occupant_args, 1);

    // Two pages from `address` reach the occupant's page on kCore1.
    BufferShardingArgs args(
        ShardSpecBuffer(
            CoreRangeSet(CoreRange(kCore0, kCore1)), {64, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {4, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    addressed::set_allocation_address(args, address);
    const std::string error = error_of([&] { BufferImpl::create(device, 4 * kPage, kPage, BufferType::L1, args); });

    EXPECT_TRUE(contains(error, fmt::format("per-core buffer {}", occupant->unique_id()))) << error;
    EXPECT_TRUE(contains(error, kCore1.str())) << error;
}

TEST_F(AddressedAllocationTest, FreedAddressCanBeTakenAgain) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr address = free_l1(device, 1);
    auto args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(args, address);

    auto first = create(device, args, 2);
    first->impl().deallocate(*first);
    auto second = create(device, args, 2);

    EXPECT_EQ(second->address(), address);
}

TEST_F(AddressedAllocationTest, PerCoreBufferTakesEachCoresAddress) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr base = free_l1(device, 4);

    auto args = two_core_args(/*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(args, {{kCore0, base}, {kCore1, base + 2 * kPage}});
    auto buffer = create(device, args, 2);

    EXPECT_EQ(per_core::get_per_core_address(*buffer, kCore0), base);
    EXPECT_EQ(per_core::get_per_core_address(*buffer, kCore1), base + 2 * kPage);
}

// kCore0 is placed before kCore1 is refused; the refusal frees it again.
TEST_F(AddressedAllocationTest, PerCoreRefusalNamesTheOccupantAndAllocatesNothing) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr base = free_l1(device, 4);
    auto occupant_args = one_core_args(kCore1, /*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(occupant_args, {{kCore1, base}});
    auto occupant = create(device, occupant_args, 1);

    auto args = two_core_args(/*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(args, {{kCore0, base}, {kCore1, base}});
    const std::string error = error_of([&] { create(device, args, 2); });
    EXPECT_TRUE(contains(error, fmt::format("per-core buffer {} at [{:#x}", occupant->unique_id(), base))) << error;

    auto retry_args = one_core_args(kCore0, /*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(retry_args, {{kCore0, base}});
    EXPECT_EQ(per_core::get_per_core_address(*create(device, retry_args, 1), kCore0), base);
}

TEST_F(AddressedAllocationTest, PerCoreNeedsAnAddressForEveryCore) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr base = free_l1(device, 1);
    auto args = two_core_args(/*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(args, {{kCore0, base}});

    EXPECT_TRUE(contains(error_of([&] { create(device, args, 2); }), "has no address for core")) << base;
}

TEST_F(AddressedAllocationTest, RefusesMisalignedAddressesAndMixedForms) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr base = free_l1(device, 1);

    auto misaligned = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(misaligned, base + 4);
    EXPECT_TRUE(contains(error_of([&] { create(device, misaligned, 2); }), "is not a multiple of"));

    auto per_core_with_one_address = two_core_args(/*per_core_allocation=*/true);
    addressed::set_allocation_address(per_core_with_one_address, base);
    EXPECT_TRUE(contains(error_of([&] { create(device, per_core_with_one_address, 2); }), "takes an address per core"));
}

TEST_F(AddressedAllocationTest, RefusesAnAddressForABufferOfSizeZero) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr base = free_l1(device, 1);

    auto lockstep_args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(lockstep_args, base);
    EXPECT_TRUE(contains(
        error_of([&] { BufferImpl::create(device, 0, kPage, BufferType::L1, lockstep_args); }), "of size 0"));

    auto per_core_args = two_core_args(/*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(per_core_args, {{kCore0, base}, {kCore1, base}});
    EXPECT_TRUE(contains(
        error_of([&] { BufferImpl::create(device, 0, kPage, BufferType::L1, per_core_args); }), "of size 0"));
}

namespace {

// Blocks every allocation, as graph capture in RunMode::NO_DISPATCH does.
class BlockingGraphHooks : public IGraphHooks {
public:
    bool hook_allocate(const Buffer*) override { return true; }
    bool hook_deallocate(Buffer*) override { return true; }
    bool hook_program(Program*) override { return true; }
    bool hook_write_to_device(const Buffer*) override { return true; }
    bool hook_write_to_device(const distributed::MeshBuffer*) override { return true; }
    bool hook_read_from_device(Buffer*) override { return true; }
    bool hook_read_from_device(const distributed::MeshBuffer*) override { return true; }
};

}  // namespace

TEST_F(AddressedAllocationTest, RefusesAnAddressWhenAGraphCaptureHookSkipsAllocation) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr base = free_l1(device, 1);
    auto lockstep_args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(lockstep_args, base);
    auto per_core_args = two_core_args(/*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(per_core_args, {{kCore0, base}, {kCore1, base}});

    GraphTracker::instance().add_hook(std::make_shared<BlockingGraphHooks>());
    const std::string lockstep_error = error_of([&] { create(device, lockstep_args, 2); });
    const std::string per_core_error = error_of([&] { create(device, per_core_args, 2); });
    GraphTracker::instance().clear_hook();

    EXPECT_TRUE(contains(lockstep_error, "graph capture hook skips allocation")) << lockstep_error;
    EXPECT_TRUE(contains(per_core_error, "graph capture hook skips allocation")) << per_core_error;
    EXPECT_EQ(create(device, lockstep_args, 2)->address(), base);
}

// A buffer over memory it does not own takes the address it is given. Sharding args that ask for another are refused;
// those of a buffer allocated at that address, as a view of it passes on, are not.
TEST_F(AddressedAllocationTest, RefusesAnAddressForABufferOverMemoryItDoesNotOwn) {
    auto& mesh = *this->devices_[0];
    auto* device = mesh.impl().get_devices()[0];
    const DeviceAddr base = free_l1(device, 2);
    auto args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(args, base);
    const distributed::ReplicatedBufferConfig mesh_config{.size = 2 * kPage};
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = kPage, .buffer_type = BufferType::L1, .sharding_args = args};

    const std::string error =
        error_of([&] { BufferImpl::create(device, base + kPage, 2 * kPage, kPage, BufferType::L1, args); });
    EXPECT_TRUE(contains(error, "over memory it does not own")) << error;
    const std::string mesh_error =
        error_of([&] { distributed::MeshBuffer::create(mesh_config, local_config, &mesh, base + kPage); });
    EXPECT_TRUE(contains(mesh_error, "over memory it does not own")) << mesh_error;

    auto per_core_args = two_core_args(/*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(per_core_args, {{kCore0, base}, {kCore1, base}});
    EXPECT_TRUE(contains(
        error_of([&] { BufferImpl::create(device, base, 2 * kPage, kPage, BufferType::L1, per_core_args); }),
        "over memory it does not own"));

    auto mesh_buffer = distributed::MeshBuffer::create(mesh_config, local_config, &mesh);
    auto view = distributed::MeshBuffer::create_view(*mesh_buffer, local_config, &mesh, base);
    EXPECT_EQ(view->get_device_buffer(kDevice)->address(), base);
}

// A mesh lockstep buffer at a given address is mirrored onto the device, where a per-core request there is refused.
TEST_F(AddressedAllocationTest, MeshBufferTakesTheGivenAddressOnItsDevices) {
    auto& mesh = *this->devices_[0];
    auto* device = mesh.impl().get_devices()[0];
    const DeviceAddr address = free_l1(device, 1);

    auto args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(args, address);
    auto mesh_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = 2 * kPage},
        distributed::DeviceLocalBufferConfig{.page_size = kPage, .buffer_type = BufferType::L1, .sharding_args = args},
        &mesh);
    EXPECT_EQ(mesh_buffer->address(), address);
    EXPECT_EQ(mesh_buffer->get_device_buffer(kDevice)->address(), address);

    auto per_core_args = one_core_args(kCore0, /*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(per_core_args, {{kCore0, address}});
    EXPECT_TRUE(contains(
        error_of([&] { create(device, per_core_args, 1); }),
        fmt::format("a MeshBuffer's lockstep allocation at [{:#x}", address)));
}

// Without addresses, buffers still go where first fit puts them.
TEST_F(AddressedAllocationTest, BuffersWithoutAddressesUseFirstFit) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const auto args = two_core_args(/*per_core_allocation=*/false);
    EXPECT_FALSE(addressed::get_allocation_address(args).has_value());
    EXPECT_TRUE(addressed::get_per_core_allocation_addresses(args).empty());

    DeviceAddr first_fit = 0;
    {
        auto probe = create(device, args, 2);
        first_fit = probe->address();
    }
    EXPECT_EQ(create(device, args, 2)->address(), first_fit);
}

namespace {

// The allocations on `core` that start at `start`.
std::vector<per_core::L1Allocation> allocations_at(
    const distributed::MeshDevice& mesh, const CoreCoord& core, DeviceAddr start) {
    std::vector<per_core::L1Allocation> at_start;
    for (const per_core::L1Allocation& allocation : per_core::get_l1_allocations(mesh, kDevice, core)) {
        if (allocation.start == start) {
            at_start.push_back(allocation);
        }
    }
    return at_start;
}

}  // namespace

// Each allocation is reported with its allocator and buffer, a MeshBuffer's once, and leaves the report when freed.
TEST_F(AddressedAllocationTest, L1AllocationsNameTheirAllocatorAndBuffer) {
    auto& mesh = *this->devices_[0];
    auto* device = mesh.impl().get_devices()[0];
    const DeviceAddr base = free_l1(device, 4);

    auto per_core_args = one_core_args(kCore1, /*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(per_core_args, {{kCore1, base}});
    auto per_core_buffer = create(device, per_core_args, 1);

    auto lockstep_args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(lockstep_args, base + kPage);
    auto lockstep_buffer = create(device, lockstep_args, 2);

    auto mesh_args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(mesh_args, base + 2 * kPage);
    auto mesh_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = 2 * kPage},
        distributed::DeviceLocalBufferConfig{
            .page_size = kPage, .buffer_type = BufferType::L1, .sharding_args = mesh_args},
        &mesh);

    const auto per_core = allocations_at(mesh, kCore1, base);
    ASSERT_EQ(per_core.size(), 1u);
    EXPECT_EQ(per_core[0].kind, per_core::L1AllocationKind::PerCore);
    EXPECT_EQ(
        per_core[0].allocator_id,
        device->allocator_impl()->get_bank_ids_from_logical_core(BufferType::L1, kCore1)[0] + 1);
    EXPECT_EQ(per_core[0].buffer_id, per_core_buffer->unique_id());
    EXPECT_TRUE(allocations_at(mesh, kCore0, base).empty());

    const auto lockstep = allocations_at(mesh, kCore0, base + kPage);
    ASSERT_EQ(lockstep.size(), 1u);
    EXPECT_EQ(lockstep[0].kind, per_core::L1AllocationKind::Lockstep);
    EXPECT_EQ(lockstep[0].allocator_id, 0u);
    EXPECT_EQ(lockstep[0].buffer_id, lockstep_buffer->unique_id());

    // The mesh allocator's own record of it is not reported again.
    const auto mirror = allocations_at(mesh, kCore0, base + 2 * kPage);
    ASSERT_EQ(mirror.size(), 1u);
    EXPECT_EQ(mirror[0].kind, per_core::L1AllocationKind::MeshBufferMirror);
    EXPECT_EQ(mirror[0].allocator_id, 0u);
    EXPECT_EQ(mirror[0].buffer_id, mesh_buffer->unique_id());

    per_core_buffer->impl().deallocate(*per_core_buffer);
    lockstep_buffer->impl().deallocate(*lockstep_buffer);
    mesh_buffer->deallocate();
    EXPECT_TRUE(allocations_at(mesh, kCore1, base).empty());
    EXPECT_TRUE(allocations_at(mesh, kCore0, base + kPage).empty());
    EXPECT_TRUE(allocations_at(mesh, kCore0, base + 2 * kPage).empty());
}

namespace {

std::pair<distributed::MeshSocket, distributed::MeshSocket> make_socket(
    const std::shared_ptr<distributed::MeshDevice>& mesh, const distributed::SocketMemoryConfig& mem_config) {
    distributed::SocketConnection connection(
        distributed::MeshCoreCoord(kDevice, kCore0), distributed::MeshCoreCoord(kDevice, kCore1));
    return distributed::MeshSocket::create_socket_pair(mesh, mesh, distributed::SocketConfig({connection}, mem_config));
}

distributed::SocketMemoryConfig socket_memory(bool per_core_allocation) {
    return distributed::SocketMemoryConfig(
        BufferType::L1, 2 * kPage, std::nullopt, std::nullopt, /*per_core_allocation=*/per_core_allocation);
}

}  // namespace

TEST_F(AddressedAllocationTest, PerCoreSocketTakesTheGivenAddresses) {
    auto mesh = this->devices_[0];
    const DeviceAddr base = free_l1(mesh->impl().get_devices()[0], 8);
    auto mem_config = socket_memory(/*per_core_allocation=*/true);
    mem_config.fifo_address = base;
    mem_config.receiver_config_address = base + 4 * kPage;
    mem_config.sender_config_address = base + 6 * kPage;

    auto [send_socket, recv_socket] = make_socket(mesh, mem_config);

    EXPECT_EQ(per_core::get_per_core_address(*recv_socket.get_data_buffer(), kDevice, kCore1), base);
    EXPECT_EQ(per_core::get_per_core_address(*recv_socket.get_config_buffer(), kDevice, kCore1), base + 4 * kPage);
    EXPECT_EQ(per_core::get_per_core_address(*send_socket.get_config_buffer(), kDevice, kCore0), base + 6 * kPage);
}

TEST_F(AddressedAllocationTest, LockstepSocketTakesTheGivenAddresses) {
    auto mesh = this->devices_[0];
    const DeviceAddr base = free_l1(mesh->impl().get_devices()[0], 8);
    auto mem_config = socket_memory(/*per_core_allocation=*/false);
    mem_config.fifo_address = base;
    mem_config.receiver_config_address = base + 4 * kPage;
    mem_config.sender_config_address = base + 6 * kPage;

    auto [send_socket, recv_socket] = make_socket(mesh, mem_config);

    EXPECT_EQ(recv_socket.get_data_buffer()->address(), base);
    EXPECT_EQ(recv_socket.get_config_buffer()->address(), base + 4 * kPage);
    EXPECT_EQ(send_socket.get_config_buffer()->address(), base + 6 * kPage);
}

TEST_F(AddressedAllocationTest, SocketRefusesAnOccupiedFifoRange) {
    auto mesh = this->devices_[0];
    auto* device = mesh->impl().get_devices()[0];
    const DeviceAddr base = free_l1(device, 4);
    auto occupant_args = one_core_args(kCore1, /*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(occupant_args, {{kCore1, base + kPage}});
    auto occupant = create(device, occupant_args, 1);

    auto mem_config = socket_memory(/*per_core_allocation=*/true);
    mem_config.fifo_address = base;
    const std::string error = error_of([&] { make_socket(mesh, mem_config); });

    EXPECT_TRUE(contains(error, fmt::format("per-core buffer {}", occupant->unique_id()))) << error;
}

}  // namespace tt::tt_metal
