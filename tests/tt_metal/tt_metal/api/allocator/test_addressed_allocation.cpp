// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// L1 and DRAM allocation at caller-given addresses (experimental::addressed_allocation). Needs a device in slow
// dispatch; the fixture opens it with the HYBRID allocator.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <gtest/gtest.h>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/experimental/addressed_allocation/allocator_state.hpp>
#include <tt-metalium/experimental/addressed_allocation/buffer.hpp>
#include <tt-metalium/experimental/allocator.hpp>
#include <tt-metalium/experimental/per_core_allocation/allocator_state.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/program_preparation.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/buffer.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "distributed/mesh_buffer_placement.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "distributed/multihost/single_host_context.hpp"
#include "impl/allocator/algorithms/address_ranges.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "tests/tt_metal/tt_metal/api/allocator/hybrid_allocator_fixture.hpp"
#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"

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

// One page on each of kCore0 and kCore1 at `address`, through `device`'s own allocator.
std::shared_ptr<Buffer> l1_at(IDevice* device, DeviceAddr address) {
    auto args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(args, address);
    return create(device, args, 2);
}

// The same as a MeshBuffer.
std::shared_ptr<distributed::MeshBuffer> l1_at(distributed::MeshDevice& mesh, DeviceAddr address) {
    auto args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(args, address);
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = 2 * kPage},
        distributed::DeviceLocalBufferConfig{.page_size = kPage, .buffer_type = BufferType::L1, .sharding_args = args},
        &mesh);
}

// One page on `core` at `address`, per-core.
std::shared_ptr<Buffer> per_core_l1_at(IDevice* device, const CoreCoord& core, DeviceAddr address) {
    auto args = one_core_args(core, /*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(args, {{core, address}});
    return create(device, args, 1);
}

// A pipe space on kCore0 and kCore1, whose persistent L1 starts at the bottom of `mesh`'s free L1.
experimental::PrefetcherPipeSpace pipe_space_on(distributed::MeshDevice& mesh) {
    return experimental::CreatePrefetcherPipeSpace(
        mesh.mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = CoreRangeSet(CoreRange(kCore0)),
            .receiver_domain = CoreRangeSet(CoreRange(kCore1)),
            .ring_size = 4096,
            .max_receivers_per_pipe = 1,
        });
}

// An address inside the persistent L1 pipe_space_on takes, which is free again.
DeviceAddr pipe_space_l1(distributed::MeshDevice& mesh) {
    const DeviceAddr alignment =
        std::max(mesh.allocator()->get_alignment(BufferType::L1), mesh.allocator()->get_alignment(BufferType::DRAM));
    return tt::align(DeviceAddr{pipe_space_on(mesh).buffer_address()}, alignment);
}

// One page on each of DRAM banks 0 and 1.
BufferShardingArgs two_bank_args() {
    return BufferShardingArgs(
        ShardSpecBuffer(
            CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(1, 0))),
            {32, 32},
            ShardOrientation::ROW_MAJOR,
            {32, 32},
            {2, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
}

BufferShardingArgs with_address(BufferShardingArgs args, std::optional<DeviceAddr> address) {
    if (address.has_value()) {
        addressed::set_allocation_address(args, *address);
    }
    return args;
}

// Interleaved DRAM of `pages` pages on every bank of a device, at `address` when given.
std::shared_ptr<Buffer> dram_on(IDevice* device, uint32_t pages, std::optional<DeviceAddr> address = std::nullopt) {
    const DeviceAddr size = DeviceAddr{pages} * device->allocator()->get_num_banks(BufferType::DRAM) * kPage;
    return BufferImpl::create(device, size, kPage, BufferType::DRAM, with_address(BufferShardingArgs(), address));
}

// The same as a MeshBuffer.
std::shared_ptr<distributed::MeshBuffer> dram_on(
    distributed::MeshDevice& mesh, uint32_t pages, std::optional<DeviceAddr> address = std::nullopt) {
    const DeviceAddr size = DeviceAddr{pages} * mesh.allocator()->get_num_banks(BufferType::DRAM) * kPage;
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = size},
        distributed::DeviceLocalBufferConfig{
            .page_size = kPage,
            .buffer_type = BufferType::DRAM,
            .sharding_args = with_address(BufferShardingArgs(), address)},
        &mesh);
}

constexpr int kConcurrentRounds = 200;

// Places through `first` and `second` at the same time, each on its own thread, and frees what they placed, for
// kConcurrentRounds rounds. Returns the number of rounds in which neither, one and both of them were placed.
template <typename First, typename Second>
std::array<int, 3> place_concurrently(const First& first, const Second& second) {
    std::array<std::atomic<int>, kConcurrentRounds> placed{};
    std::atomic<int> arrivals{0};
    // Spins, since a thread that sleeps here wakes too late to meet the other one in the placement.
    const auto meet = [&](int meeting) {
        arrivals++;
        while (arrivals < 2 * meeting) {
            std::this_thread::yield();
        }
    };
    const auto place_each_round = [&](const auto& place) {
        for (int round = 0; round < kConcurrentRounds; round++) {
            meet(2 * round + 1);
            std::optional<decltype(place())> held;
            const std::string error = error_of([&] { held.emplace(place()); });
            if (held.has_value()) {
                placed[round]++;
            } else {
                EXPECT_TRUE(contains(error, "is not free") || contains(error, "overlaps an existing L1 allocation"))
                    << error;
            }
            meet(2 * round + 2);
        }
    };
    std::thread other([&] { place_each_round(second); });
    place_each_round(first);
    other.join();

    std::array<int, 3> rounds{};
    for (const auto& placements : placed) {
        rounds[placements]++;
    }
    return rounds;
}
constexpr std::array<int, 3> kOneEachRound{0, kConcurrentRounds, 0};

// Another mesh over `mesh`'s chip, with many buffers from `place`. A placement through an allocator made earlier reads
// this one's after the others', which leaves time for another placement in between.
struct CrowdedMesh {
    std::shared_ptr<distributed::MeshDevice> mesh;
    std::vector<std::shared_ptr<Buffer>> buffers;
};
template <typename Place>
CrowdedMesh crowded_mesh_over(distributed::MeshDevice& mesh, const Place& place) {
    CrowdedMesh crowded{.mesh = mesh.create_submesh(distributed::MeshShape(1, 1)), .buffers = {}};
    for (int count = 0; count < 500; count++) {
        crowded.buffers.push_back(place(crowded.mesh.get()));
    }
    return crowded;
}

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
    EXPECT_TRUE(
        contains(error_of([&] { BufferImpl::create(device, 0, kPage, BufferType::L1, lockstep_args); }), "of size 0"));

    auto per_core_args = two_core_args(/*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(per_core_args, {{kCore0, base}, {kCore1, base}});
    EXPECT_TRUE(
        contains(error_of([&] { BufferImpl::create(device, 0, kPage, BufferType::L1, per_core_args); }), "of size 0"));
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

// A buffer over memory it does not own takes the address it is given, and sharding args that ask for one are refused,
// even for that address.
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
    ASSERT_EQ(mesh_buffer->address(), base);
    EXPECT_TRUE(contains(
        error_of([&] { distributed::MeshBuffer::create_view(*mesh_buffer, local_config, &mesh, base); }),
        "over memory it does not own"));
}

// A MeshBuffer keeps its config without the addresses it was allocated at: its views, at its address or inside it, and
// a buffer made from that config are no requests for them.
TEST_F(AddressedAllocationTest, MeshBufferKeepsItsConfigWithoutTheGivenAddresses) {
    auto& mesh = *this->devices_[0];
    const DeviceAddr base = free_l1(mesh.impl().get_devices()[0], 2);
    const distributed::ReplicatedBufferConfig mesh_config{.size = 2 * kPage};
    auto mesh_buffer_at = [&](const BufferShardingArgs& args) {
        return distributed::MeshBuffer::create(
            mesh_config,
            distributed::DeviceLocalBufferConfig{
                .page_size = kPage, .buffer_type = BufferType::L1, .sharding_args = args},
            &mesh);
    };

    auto args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(args, base);
    auto mesh_buffer = mesh_buffer_at(args);
    ASSERT_EQ(mesh_buffer->address(), base);
    const distributed::DeviceLocalBufferConfig& kept = mesh_buffer->device_local_config();
    EXPECT_FALSE(addressed::get_allocation_address(kept.sharding_args).has_value());
    for (const DeviceAddr at : {base, base + kPage}) {
        auto view = distributed::MeshBuffer::create_view(*mesh_buffer, kept, &mesh, at);
        EXPECT_EQ(view->get_device_buffer(kDevice)->address(), at);
    }
    EXPECT_NE(distributed::MeshBuffer::create(mesh_config, kept, &mesh)->address(), base);

    auto per_core_args = two_core_args(/*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(per_core_args, {{kCore0, base + kPage}, {kCore1, base + kPage}});
    auto per_core_buffer = mesh_buffer_at(per_core_args);
    EXPECT_EQ(per_core::get_per_core_address(*per_core_buffer, kDevice, kCore1), base + kPage);
    EXPECT_TRUE(
        addressed::get_per_core_allocation_addresses(per_core_buffer->device_local_config().sharding_args).empty());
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
        fmt::format("MeshBuffer {}'s lockstep allocation at [{:#x}", mesh_buffer->unique_id().value(), address)));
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

// DRAM at a given address, interleaved and sharded, on a device and on a mesh.
TEST_F(AddressedAllocationTest, DramBuffersTakeTheGivenAddress) {
    auto& mesh = *this->devices_[0];
    auto* device = mesh.impl().get_devices()[0];
    {
        const DeviceAddr base = dram_on(device, 4)->address();
        auto interleaved = dram_on(device, 1, base + kPage);
        EXPECT_EQ(interleaved->address(), base + kPage);
        auto sharded = BufferImpl::create(
            device, 2 * kPage, kPage, BufferType::DRAM, with_address(two_bank_args(), base + 3 * kPage));
        EXPECT_EQ(sharded->address(), base + 3 * kPage);
    }

    const DeviceAddr base = dram_on(mesh, 4)->address();
    auto interleaved = dram_on(mesh, 1, base + kPage);
    EXPECT_EQ(interleaved->address(), base + kPage);
    EXPECT_EQ(interleaved->get_device_buffer(kDevice)->address(), base + kPage);
    auto sharded = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = 2 * kPage},
        distributed::DeviceLocalBufferConfig{
            .page_size = kPage,
            .buffer_type = BufferType::DRAM,
            .sharding_args = with_address(two_bank_args(), base + 3 * kPage)},
        &mesh);
    EXPECT_EQ(sharded->address(), base + 3 * kPage);
    EXPECT_EQ(sharded->get_device_buffer(kDevice)->address(), base + 3 * kPage);
}

// Kernels reach buffers at given addresses. Each of two cores copies a page of the source, in DRAM or in the other
// core's L1, to its own page of a per-core buffer, and from there to a page of a DRAM buffer.
TEST_F(AddressedAllocationTest, KernelsReadAndWriteBuffersAtTheGivenAddresses) {
    auto& mesh = *this->devices_[0];
    auto* device = mesh.impl().get_devices()[0];
    auto& queue = mesh.mesh_command_queue(0);
    const bool runs_kernels = MetalContext::instance().get_cluster().get_target_device_type() != tt::TargetDevice::Mock;
    constexpr size_t kWords = kPage / sizeof(uint32_t);
    const std::array<CoreCoord, 2> cores{kCore0, kCore1};

    // None of the addresses is the one first fit gives: the bottom of the free DRAM, the top of the free L1.
    const DeviceAddr dram = dram_on(mesh, 4)->address();
    const DeviceAddr l1 = free_l1(device, 4);
    const std::array<DeviceAddr, 2> landings{l1 + kPage, l1 + 2 * kPage};

    // One page on each core, as an accessor needs it described.
    BufferShardingArgs l1_args(
        BufferDistributionSpec(Shape({2, 1}), Shape({1, 1}), std::vector<CoreCoord>(cores.begin(), cores.end())));
    addressed::set_allocation_address(l1_args, l1);
    auto l1_source = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = 2 * kPage},
        distributed::DeviceLocalBufferConfig{
            .page_size = kPage, .buffer_type = BufferType::L1, .sharding_args = l1_args},
        &mesh);
    auto dram_source = dram_on(mesh, 1, dram + kPage);
    auto destination = dram_on(mesh, 1, dram + 3 * kPage);
    auto landing_args = two_core_args(/*per_core_allocation=*/true);
    addressed::set_per_core_allocation_addresses(landing_args, {{kCore0, landings[0]}, {kCore1, landings[1]}});
    auto landing = create(device, landing_args, 2);

    uint32_t next_word = 0xA0000000;
    for (const auto& source : {dram_source, l1_source}) {
        SCOPED_TRACE(source == l1_source ? "source in L1" : "source in DRAM");
        std::vector<uint32_t> data(source->size() / sizeof(uint32_t));
        std::iota(data.begin(), data.end(), next_word);
        next_word += data.size();
        distributed::WriteShard(queue, source, data, kDevice, /*blocking=*/true);

        std::vector<uint32_t> compile_args;
        TensorAccessorArgs(*source).append_to(compile_args);
        TensorAccessorArgs(*destination).append_to(compile_args);
        Program program = CreateProgram();
        const KernelHandle kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/api/allocator/kernels/copy_page.cpp",
            CoreRange(kCore0, kCore1),
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
                .compile_args = compile_args});
        for (uint32_t i = 0; i < cores.size(); i++) {
            SetRuntimeArgs(
                program,
                kernel,
                cores[i],
                {static_cast<uint32_t>(source->address()),
                 1 - i,
                 static_cast<uint32_t>(landings[i]),
                 static_cast<uint32_t>(destination->address()),
                 i});
        }
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh.shape()), std::move(program));
        experimental::program_preparation::compile(mesh, workload);
        if (!runs_kernels) {
            continue;
        }
        distributed::EnqueueMeshWorkload(queue, workload, /*blocking=*/true);

        std::vector<uint32_t> written;
        distributed::ReadShard(queue, written, destination, kDevice);
        for (uint32_t i = 0; i < cores.size(); i++) {
            const auto page = data.begin() + ((1 - i) * kWords);
            const std::vector<uint32_t> expected(page, page + kWords);
            std::vector<uint32_t> landed;
            detail::ReadFromDeviceL1(device, cores[i], static_cast<uint32_t>(landings[i]), kPage, landed);
            EXPECT_EQ(landed, expected) << "landing on " << cores[i].str();
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), written.begin() + (i * kWords)))
                << "destination page " << i;
        }
    }
    if (!runs_kernels) {
        GTEST_SKIP() << "A mock device runs no kernels";
    }
}

// A refused DRAM request names what holds the range, at its address or overlapping it, and allocates nothing; the range
// is free again once its holder is.
TEST_F(AddressedAllocationTest, DramRefusalNamesTheOccupantAndAllocatesNothing) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr base = dram_on(device, 4)->address();
    auto occupant = dram_on(device, 1, base + kPage);
    const std::string held_by =
        fmt::format("Held by: buffer {} at [{:#x}, {:#x})", occupant->unique_id(), base + kPage, base + 2 * kPage);
    const auto before = device->allocator_impl()->get_dram_allocations();

    const std::string same_address = error_of([&] { dram_on(device, 1, base + kPage); });
    EXPECT_TRUE(contains(same_address, "Cannot allocate DRAM buffer")) << same_address;
    EXPECT_TRUE(contains(same_address, held_by)) << same_address;
    const std::string overlapping = error_of([&] { dram_on(device, 2, base); });
    EXPECT_TRUE(contains(overlapping, held_by)) << overlapping;
    EXPECT_EQ(device->allocator_impl()->get_dram_allocations(), before);

    occupant.reset();
    EXPECT_EQ(dram_on(device, 2, base)->address(), base);
}

TEST_F(AddressedAllocationTest, DramRefusesAddressesItCannotTake) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const DeviceAddr base = dram_on(device, 1)->address();
    const DeviceAddr alignment = device->allocator()->get_alignment(BufferType::DRAM);
    const DeviceAddr top = tt::align(
        device->allocator_impl()->get_base_allocator_addr(HalMemType::DRAM) +
            device->allocator_impl()->get_bank_size(BufferType::DRAM),
        alignment);

    EXPECT_TRUE(contains(error_of([&] { dram_on(device, 1, base + alignment / 2); }), "is not a multiple of"));
    EXPECT_TRUE(contains(error_of([&] { dram_on(device, 1, top); }), "Nothing is allocated there"));

    auto per_core = two_bank_args();
    addressed::set_per_core_allocation_addresses(per_core, {{CoreCoord(0, 0), base}, {CoreCoord(1, 0), base}});
    EXPECT_TRUE(contains(
        error_of([&] { BufferImpl::create(device, 2 * kPage, kPage, BufferType::DRAM, per_core); }),
        "A DRAM buffer takes one address on every bank"));
}

// Each of a chip's allocators (its own, and every mesh's spanning it) keeps its DRAM apart, and first fit in one does
// not look at the others. A placement at a given address through any of them is refused where another holds DRAM.
TEST_F(AddressedAllocationTest, DramPlacementAvoidsAnotherAllocatorsDram) {
    auto& mesh = *this->devices_[0];
    auto submesh = mesh.create_submesh(distributed::MeshShape(1, 1));
    auto* device = mesh.impl().get_devices()[0];
    const DeviceAddr base = dram_on(mesh, 1)->address();
    ASSERT_EQ(dram_on(*submesh, 1)->address(), base);
    ASSERT_EQ(dram_on(device, 1)->address(), base);

    {
        auto held = dram_on(device, 1, base);
        const std::string held_by = fmt::format("buffer {} at [{:#x}", held->unique_id(), base);
        const std::string mesh_error = error_of([&] { dram_on(mesh, 1, base); });
        EXPECT_TRUE(contains(mesh_error, held_by)) << mesh_error;
        const std::string submesh_error = error_of([&] { dram_on(*submesh, 1, base); });
        EXPECT_TRUE(contains(submesh_error, held_by)) << submesh_error;
    }
    {
        auto held = dram_on(*submesh, 1, base);
        const std::string held_by = fmt::format("buffer {} at [{:#x}", held->unique_id().value(), base);
        const std::string mesh_error = error_of([&] { dram_on(mesh, 1, base); });
        EXPECT_TRUE(contains(mesh_error, held_by)) << mesh_error;
        EXPECT_TRUE(contains(mesh_error, fmt::format("on every bank of mesh {}", submesh->id()))) << mesh_error;
        const std::string device_error = error_of([&] { dram_on(device, 1, base); });
        EXPECT_TRUE(contains(device_error, held_by)) << device_error;
    }
    {
        auto held = dram_on(mesh, 1, base);
        const std::string held_by = fmt::format("buffer {} at [{:#x}", held->unique_id().value(), base);
        const std::string submesh_error = error_of([&] { dram_on(*submesh, 1, base); });
        EXPECT_TRUE(contains(submesh_error, held_by)) << submesh_error;
    }
    EXPECT_EQ(dram_on(device, 1, base)->address(), base);
    EXPECT_EQ(dram_on(*submesh, 1, base)->address(), base);
    EXPECT_EQ(dram_on(mesh, 1, base)->address(), base);
}

TEST_F(AddressedAllocationTest, ConcurrentDramPlacementsTakeARangeOnce) {
    auto& mesh = *this->devices_[0];
    auto submesh = mesh.create_submesh(distributed::MeshShape(1, 1));
    auto* device = mesh.impl().get_devices()[0];
    const auto crowded = crowded_mesh_over(mesh, [](IDevice* on) { return dram_on(on, 1); });
    const DeviceAddr base = dram_on(*crowded.mesh, 1)->address();

    const auto on_mesh = [&] { return dram_on(static_cast<IDevice*>(&mesh), 1, base); };
    const auto on_submesh = [&] { return dram_on(static_cast<IDevice*>(submesh.get()), 1, base); };
    const auto on_device = [&] { return dram_on(device, 1, base); };
    EXPECT_EQ(place_concurrently(on_mesh, on_submesh), kOneEachRound);
    EXPECT_EQ(place_concurrently(on_mesh, on_device), kOneEachRound);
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

// A lockstep range an allocator holds without its buffer, as synchronizing it with its submeshes leaves it, is reported
// on its own, even where it starts at a MeshBuffer's mirror: the allocations cover what is occupied.
TEST_F(AddressedAllocationTest, L1AllocationsReportARangeHeldWithoutItsBuffer) {
    auto& mesh = *this->devices_[0];
    auto submesh = mesh.create_submesh(distributed::MeshShape(1, 1));
    const DeviceAddr base = free_l1(mesh.impl().get_devices()[0], 2);

    auto first = l1_at(*submesh, base);
    {
        // The mesh takes the submesh's two touching allocations as one range with no buffer, as aggregating unit mesh
        // tensors does; the second is then freed on the submesh.
        auto second = l1_at(*submesh, base + kPage);
        experimental::synchronize_allocator_state(mesh.allocator().get(), {submesh->allocator().get()});
    }

    for (const CoreCoord& core : {kCore0, kCore1}) {
        std::vector<std::pair<DeviceAddr, DeviceAddr>> reported;
        for (const per_core::L1Allocation& allocation : per_core::get_l1_allocations(mesh, kDevice, core)) {
            reported.emplace_back(allocation.start, allocation.end);
        }
        EXPECT_EQ(allocator::coalesce(reported), per_core::get_l1_occupied_ranges(mesh, kDevice, core));
    }
    const auto at_base = allocations_at(mesh, kCore0, base);
    ASSERT_EQ(at_base.size(), 2u);
    EXPECT_EQ(at_base[0].kind, per_core::L1AllocationKind::MeshBufferMirror);
    EXPECT_EQ(at_base[0].buffer_id, first->unique_id());
    EXPECT_EQ(at_base[1].kind, per_core::L1AllocationKind::Lockstep);
    EXPECT_EQ(at_base[1].end, base + 2 * kPage);
    EXPECT_FALSE(at_base[1].buffer_id.has_value());
}

// A coordinate with another number of dimensions than the mesh is refused, not looked up.
TEST_F(AddressedAllocationTest, L1ReportsRefuseACoordinateOfAnotherRank) {
    auto& mesh = *this->devices_[0];
    const distributed::MeshCoordinate three_dimensional(0, 0, 0);
    EXPECT_ANY_THROW(per_core::get_l1_allocations(mesh, three_dimensional, kCore0));
    EXPECT_ANY_THROW(per_core::get_l1_allocations(mesh, three_dimensional));
    EXPECT_ANY_THROW(per_core::get_l1_occupied_ranges(mesh, three_dimensional, kCore0));
    EXPECT_ANY_THROW(per_core::get_l1_occupied_ranges(mesh, three_dimensional));
}

namespace {

using DramReport = std::vector<std::tuple<DeviceAddr, DeviceAddr, std::optional<int>, std::optional<uint64_t>>>;

DramReport dram_report(const distributed::MeshDevice& mesh) {
    DramReport report;
    for (const addressed::DramAllocation& allocation : addressed::get_dram_allocations(mesh, kDevice)) {
        report.emplace_back(allocation.start, allocation.end, allocation.mesh_id, allocation.buffer_id);
    }
    return report;
}

// The DRAM allocations of the device that start at `start`.
std::vector<addressed::DramAllocation> dram_allocations_at(const distributed::MeshDevice& mesh, DeviceAddr start) {
    std::vector<addressed::DramAllocation> at_start;
    for (const addressed::DramAllocation& allocation : addressed::get_dram_allocations(mesh, kDevice)) {
        if (allocation.start == start) {
            at_start.push_back(allocation);
        }
    }
    return at_start;
}

}  // namespace

// Each DRAM allocation on the device is reported once, with the allocator holding it (the device's own, the mesh's or a
// submesh's) and its buffer, and leaves the report when freed. A range a mesh holds without its buffer is reported too.
TEST_F(AddressedAllocationTest, DramAllocationsNameTheirAllocatorAndBuffer) {
    auto& mesh = *this->devices_[0];
    auto submesh = mesh.create_submesh(distributed::MeshShape(1, 1));
    auto* device = mesh.impl().get_devices()[0];
    const DeviceAddr base = dram_on(mesh, 3)->address();
    auto device_buffer = dram_on(device, 1, base);
    auto mesh_buffer = dram_on(mesh, 1, base + kPage);
    auto submesh_buffer = dram_on(*submesh, 1, base + 2 * kPage);

    const auto on_device = dram_allocations_at(mesh, base);
    ASSERT_EQ(on_device.size(), 1u);
    EXPECT_EQ(on_device[0].end, base + kPage);
    EXPECT_FALSE(on_device[0].mesh_id.has_value());
    EXPECT_EQ(on_device[0].buffer_id, device_buffer->unique_id());

    const auto on_mesh = dram_allocations_at(mesh, base + kPage);
    ASSERT_EQ(on_mesh.size(), 1u);
    EXPECT_EQ(on_mesh[0].end, base + 2 * kPage);
    EXPECT_EQ(on_mesh[0].mesh_id, mesh.id());
    EXPECT_EQ(on_mesh[0].buffer_id, mesh_buffer->unique_id());

    const auto on_submesh = dram_allocations_at(mesh, base + 2 * kPage);
    ASSERT_EQ(on_submesh.size(), 1u);
    EXPECT_EQ(on_submesh[0].mesh_id, submesh->id());
    EXPECT_EQ(on_submesh[0].buffer_id, submesh_buffer->unique_id());
    EXPECT_EQ(dram_report(*submesh), dram_report(mesh));

    device_buffer.reset();
    mesh_buffer->deallocate();
    submesh_buffer->deallocate();
    for (const DeviceAddr start : {base, base + kPage, base + 2 * kPage}) {
        EXPECT_TRUE(dram_allocations_at(mesh, start).empty()) << start;
    }

    // The mesh takes the submesh's allocation as a range with no buffer, as aggregating unit mesh tensors does.
    auto held = dram_on(*submesh, 1, base);
    experimental::synchronize_allocator_state(mesh.allocator().get(), {submesh->allocator().get()});
    const auto synchronized = dram_allocations_at(mesh, base);
    ASSERT_EQ(synchronized.size(), 2u);
    for (const addressed::DramAllocation& allocation : synchronized) {
        if (allocation.mesh_id == submesh->id()) {
            EXPECT_EQ(allocation.buffer_id, held->unique_id());
        } else {
            EXPECT_EQ(allocation.mesh_id, mesh.id());
            EXPECT_FALSE(allocation.buffer_id.has_value());
        }
    }
}

TEST_F(AddressedAllocationTest, DramReportRefusesACoordinateOfAnotherRank) {
    EXPECT_ANY_THROW(addressed::get_dram_allocations(*this->devices_[0], distributed::MeshCoordinate(0, 0, 0)));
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

// An explicit empty map is a request with no addresses, not a request for first fit.
TEST_F(AddressedAllocationTest, PerCoreRefusesAnEmptyAddressMap) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    EXPECT_ANY_THROW({
        auto args = two_core_args(/*per_core_allocation=*/true);
        addressed::set_per_core_allocation_addresses(args, {});
        create(device, args, 2);
    });
}

// A pipe reserves persistent L1 on the mesh it is made on. A placement on the chip through any other allocator (the
// chip's own, or another mesh's) is refused on the pipe's cores, allowed on a core the pipe does not use, and allowed
// on the pipe's cores once the pipe is gone. The same holds the other way round, for a pipe made after the placement,
// and for a pipe made on another mesh.
TEST_F(AddressedAllocationTest, PlacementAvoidsAnotherAllocatorsPersistentL1) {
    auto parent = this->devices_[0];
    auto submesh = parent->create_submesh(distributed::MeshShape(1, 1));
    auto* device = parent->impl().get_devices()[0];
    ASSERT_GE(device->compute_with_storage_grid_size().x, 3);
    const CoreCoord unused(2, 0);
    const DeviceAddr alignment = std::max(
        device->allocator()->get_alignment(BufferType::L1), device->allocator()->get_alignment(BufferType::DRAM));

    DeviceAddr ring = 0;
    uint32_t space_address = 0;
    {
        auto space = pipe_space_on(*parent);
        space_address = space.buffer_address();
        auto pipe = space.create_pipe(kCore0, CoreRangeSet(CoreRange(kCore1)));
        ring = tt::align(pipe.buffer_address(), alignment);
        ASSERT_LT(ring + kPage, pipe.buffer_address() + pipe.ring_size());

        EXPECT_ANY_THROW(per_core_l1_at(device, kCore0, ring));
        EXPECT_ANY_THROW(l1_at(*submesh, ring));
        const std::string error = error_of([&] { pipe_space_on(*submesh); });
        EXPECT_TRUE(contains(error, "overlaps an existing L1 allocation")) << error;
        EXPECT_EQ(per_core::get_per_core_address(*per_core_l1_at(device, unused, ring), unused), ring);
    }
    {
        auto held = per_core_l1_at(device, kCore0, ring);
        EXPECT_EQ(per_core::get_per_core_address(*held, kCore0), ring);
        const std::string error = error_of([&] { pipe_space_on(*parent); });
        EXPECT_TRUE(contains(error, "overlaps an existing L1 allocation")) << error;
    }
    {
        auto held = l1_at(*submesh, ring);
        EXPECT_EQ(held->address(), ring);
        const std::string error = error_of([&] { pipe_space_on(*parent); });
        EXPECT_TRUE(contains(error, "overlaps an existing L1 allocation")) << error;
    }
    {
        auto held = per_core_l1_at(device, unused, ring);
        EXPECT_EQ(pipe_space_on(*parent).buffer_address(), space_address);
    }
    EXPECT_EQ(pipe_space_on(*parent).buffer_address(), space_address);
}

// A chip mirrors the MeshBuffers of the meshes over it, but not what a mesh's allocator holds otherwise: a range taken
// from its submeshes' allocators, and a Buffer created on the mesh itself. A placement on the chip through another
// allocator is refused there too.
TEST_F(AddressedAllocationTest, PlacementAvoidsAMeshRangeNotMirroredOnTheChip) {
    auto& mesh = *this->devices_[0];
    auto submesh = mesh.create_submesh(distributed::MeshShape(1, 1));
    auto* device = mesh.impl().get_devices()[0];
    const DeviceAddr base = pipe_space_l1(mesh);
    auto expect_refused = [&](const std::string& holder) {
        const std::string per_core_error = error_of([&] { per_core_l1_at(device, kCore1, base); });
        EXPECT_TRUE(contains(per_core_error, holder)) << per_core_error;
        const std::string device_error = error_of([&] { l1_at(device, base); });
        EXPECT_TRUE(contains(device_error, holder)) << device_error;
        const std::string submesh_error = error_of([&] { l1_at(*submesh, base); });
        EXPECT_TRUE(contains(submesh_error, holder)) << submesh_error;
        const std::string space_error = error_of([&] { pipe_space_on(*submesh); });
        EXPECT_TRUE(contains(space_error, "overlaps an existing L1 allocation")) << space_error;
    };

    {
        auto held = l1_at(*submesh, base);
        experimental::synchronize_allocator_state(mesh.allocator().get(), {submesh->allocator().get()});
    }
    expect_refused(fmt::format("a lockstep allocation at [{:#x}", base));
    experimental::synchronize_allocator_state(mesh.allocator().get(), {submesh->allocator().get()});

    {
        auto held = l1_at(static_cast<IDevice*>(&mesh), base);
        expect_refused(fmt::format("buffer {} at [{:#x}", held->unique_id(), base));
    }
    {
        auto held = per_core_l1_at(&mesh, kCore1, base);
        expect_refused(fmt::format("per-core buffer {} at [{:#x}", held->unique_id(), base));
        EXPECT_EQ(per_core::get_per_core_address(*per_core_l1_at(device, kCore0, base), kCore0), base);
    }

    EXPECT_EQ(per_core::get_per_core_address(*per_core_l1_at(device, kCore1, base), kCore1), base);
    EXPECT_EQ(l1_at(device, base)->address(), base);
    EXPECT_EQ(l1_at(*submesh, base)->address(), base);
    EXPECT_NO_THROW(pipe_space_on(*submesh));
}

// Of two threads that place over the same L1 through different allocators over a chip at the same time, one is placed
// and the other refused.
TEST_F(AddressedAllocationTest, ConcurrentPlacementsTakeARangeOnce) {
    auto& mesh = *this->devices_[0];
    auto submesh = mesh.create_submesh(distributed::MeshShape(1, 1));
    auto* device = mesh.impl().get_devices()[0];
    const DeviceAddr base = pipe_space_l1(mesh);
    const auto crowded = crowded_mesh_over(
        mesh, [](IDevice* on) { return create(on, two_core_args(/*per_core_allocation=*/false), 2); });

    const auto on_mesh = [&] { return l1_at(static_cast<IDevice*>(&mesh), base); };
    const auto on_submesh = [&] { return l1_at(static_cast<IDevice*>(submesh.get()), base); };
    const auto on_core = [&] { return per_core_l1_at(device, kCore1, base); };
    const auto pipe_on_mesh = [&] { return pipe_space_on(mesh); };
    const auto pipe_on_submesh = [&] { return pipe_space_on(*submesh); };
    EXPECT_EQ(place_concurrently(on_mesh, on_submesh), kOneEachRound);
    EXPECT_EQ(place_concurrently(on_mesh, on_core), kOneEachRound);
    EXPECT_EQ(place_concurrently(pipe_on_mesh, on_submesh), kOneEachRound);
    EXPECT_EQ(place_concurrently(pipe_on_mesh, pipe_on_submesh), kOneEachRound);
}

namespace {

// Two ranks co-owning one mesh, simulated in one process: each is a thread over its own unit mesh, which holds the
// devices that rank drives, and they exchange through all_gather, the one collective placement uses.
class SimulatedCoOwners {
public:
    static constexpr int kRanks = 2;

    class Context : public distributed::multihost::SingleHostContext {
    public:
        Context(SimulatedCoOwners& owners, int rank) : owners_(owners), rank_(rank) {}
        distributed::multihost::Rank rank() const override { return distributed::multihost::Rank(rank_); }
        distributed::multihost::Size size() const override { return distributed::multihost::Size(kRanks); }
        void all_gather(ttsl::Span<std::byte> send, ttsl::Span<std::byte> recv) const override {
            owners_.all_gather(rank_, send, recv);
        }

    private:
        SimulatedCoOwners& owners_;
        int rank_;
    };

    // Each rank's `send` in rank order, once every rank has sent.
    void all_gather(int rank, ttsl::Span<std::byte> send, ttsl::Span<std::byte> recv) {
        std::unique_lock<std::mutex> lock(mutex_);
        const uint64_t round = round_;
        sent_[rank].assign(send.begin(), send.end());
        if (++arrived_ == kRanks) {
            arrived_ = 0;
            gathered_ = sent_;
            round_++;
            done_.notify_all();
        } else if (!done_.wait_for(lock, std::chrono::seconds(60), [&] { return round_ != round; })) {
            TT_THROW("Simulated co-owner {} waited 60 s for the other in all_gather", rank);
        }
        TT_FATAL(recv.size() == kRanks * send.size(), "all_gather receive size");
        for (int r = 0; r < kRanks; r++) {
            std::copy(gathered_[r].begin(), gathered_[r].end(), recv.begin() + r * send.size());
        }
        returned_[rank]++;
    }

    // The exchanges every rank took part in.
    uint64_t rounds() {
        std::lock_guard<std::mutex> lock(mutex_);
        return round_;
    }
    // The exchanges `rank` came back from with the others' data.
    int returned(int rank) {
        std::lock_guard<std::mutex> lock(mutex_);
        return returned_[rank];
    }

private:
    std::mutex mutex_;
    std::condition_variable done_;
    uint64_t round_ = 0;
    int arrived_ = 0;
    std::array<int, kRanks> returned_{};
    std::array<std::vector<std::byte>, kRanks> sent_;
    std::array<std::vector<std::byte>, kRanks> gathered_;
};

// Places `args[rank]` on each simulated co-owner at once, each through its own mesh, and returns whether each got the
// buffer. A buffer one got is freed again. Fails the test unless both took part in the one exchange placement makes,
// and unless each either got the buffer or was refused it.
std::array<bool, 2> place_on_both_coowners(
    const std::array<distributed::MeshDevice*, 2>& meshes,
    const std::array<BufferShardingArgs, 2>& args,
    uint32_t num_pages,
    BufferType buffer_type = BufferType::L1) {
    SimulatedCoOwners owners;
    const std::vector<int> ranks{0, 1};
    std::array<bool, 2> placed{};
    std::array<std::string, 2> errors;
    auto place = [&](int rank) {
        const SimulatedCoOwners::Context context(owners, rank);
        const distributed::MeshCoOwners coowners{ranks, context};
        const distributed::DeviceLocalBufferConfig config{
            .page_size = kPage, .buffer_type = buffer_type, .sharding_args = args[rank]};
        try {
            placed[rank] = distributed::allocate_lockstep_backing_buffer(
                               *meshes[rank], config, kPage * num_pages, &coowners) != nullptr;
        } catch (const std::exception& e) {
            errors[rank] = e.what();
        }
    };
    std::thread rank1(place, 1);
    place(0);
    rank1.join();

    EXPECT_EQ(owners.rounds(), 1u);
    for (int rank : ranks) {
        EXPECT_EQ(owners.returned(rank), 1) << "co-owner " << rank;
        if (!errors[rank].empty()) {
            EXPECT_TRUE(contains(errors[rank], fmt::format("Cannot allocate {}", enchantum::to_string(buffer_type))))
                << "co-owner " << rank << ": " << errors[rank];
        }
    }
    return placed;
}

std::array<bool, 2> place_on_both_coowners(
    const std::array<distributed::MeshDevice*, 2>& meshes,
    const BufferShardingArgs& args,
    uint32_t num_pages,
    BufferType buffer_type = BufferType::L1) {
    return place_on_both_coowners(meshes, {args, args}, num_pages, buffer_type);
}

}  // namespace

// Co-owners of a mesh agree on a placement at a given address: what one of them holds there refuses it on both, as do
// requests for different addresses, and what the request may overlap (per-core L1 outside a range-lockstep buffer's
// cores) is allowed on both.
TEST_F(AddressedAllocationTest, CoOwnersAgreeOnAPlacementAtAGivenAddress) {
    if (this->devices_.size() < 2) {
        GTEST_SKIP() << "Needs two devices, one for each simulated co-owner";
    }
    const std::array<distributed::MeshDevice*, 2> meshes{this->devices_[0].get(), this->devices_[1].get()};
    IDevice* device_a = meshes[0]->impl().get_devices()[0];
    const DeviceAddr address = free_l1(device_a, 1);
    ASSERT_EQ(free_l1(meshes[1]->impl().get_devices()[0], 1), address);
    auto lockstep = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(lockstep, address);
    const std::array<bool, 2> neither{false, false};
    const std::array<bool, 2> both{true, true};

    {
        // Each co-owner asks for an address free on both, but not the same one.
        auto lower = two_core_args(/*per_core_allocation=*/false);
        addressed::set_allocation_address(lower, address - kPage);
        EXPECT_EQ(place_on_both_coowners(meshes, std::array<BufferShardingArgs, 2>{lockstep, lower}, 2), neither);
    }

    {
        // A lockstep buffer of the first co-owner's own device.
        auto held = create(device_a, lockstep, 2);
        EXPECT_EQ(place_on_both_coowners(meshes, lockstep, 2), neither);
    }
    EXPECT_EQ(place_on_both_coowners(meshes, lockstep, 2), both);

    {
        // A per-core buffer on one of the request's cores.
        auto args = one_core_args(kCore0, /*per_core_allocation=*/true);
        addressed::set_per_core_allocation_addresses(args, {{kCore0, address}});
        auto held = create(device_a, args, 1);
        EXPECT_EQ(place_on_both_coowners(meshes, lockstep, 2), neither);
    }

    {
        // A per-core buffer on a core outside a range-lockstep request's cores.
        const CoreCoord outside(2, 0);
        auto args = one_core_args(outside, /*per_core_allocation=*/true);
        addressed::set_per_core_allocation_addresses(args, {{outside, address}});
        auto held = create(device_a, args, 1);
        auto range_lockstep = two_core_args(/*per_core_allocation=*/false);
        experimental::range_lockstep_allocation::set_range_lockstep_allocation(range_lockstep, true);
        addressed::set_allocation_address(range_lockstep, address);
        EXPECT_EQ(place_on_both_coowners(meshes, range_lockstep, 2), both);
    }
}

// Co-owners agree on a DRAM placement at a given address as on an L1 one: DRAM one of them holds on its device refuses
// it on both.
TEST_F(AddressedAllocationTest, CoOwnersAgreeOnADramPlacementAtAGivenAddress) {
    if (this->devices_.size() < 2) {
        GTEST_SKIP() << "Needs two devices, one for each simulated co-owner";
    }
    const std::array<distributed::MeshDevice*, 2> meshes{this->devices_[0].get(), this->devices_[1].get()};
    IDevice* device_a = meshes[0]->impl().get_devices()[0];
    const DeviceAddr address = dram_on(*meshes[0], 1)->address();
    ASSERT_EQ(dram_on(*meshes[1], 1)->address(), address);
    const uint32_t num_pages = meshes[0]->allocator()->get_num_banks(BufferType::DRAM);
    const BufferShardingArgs args = with_address(BufferShardingArgs(), address);

    {
        auto held = dram_on(device_a, 1, address);
        EXPECT_EQ(
            place_on_both_coowners(meshes, args, num_pages, BufferType::DRAM), (std::array<bool, 2>{false, false}));
    }
    EXPECT_EQ(place_on_both_coowners(meshes, args, num_pages, BufferType::DRAM), (std::array<bool, 2>{true, true}));
}

// The device opened without HYBRID mode, whatever an earlier test left set.
class AddressedAllocationLockstepModeTest : public MeshDeviceSingleCardBufferFixture {
protected:
    void SetUp() override {
        auto& rtoptions = MetalContext::instance().rtoptions();
        previous_allocator_mode_hybrid_ = rtoptions.get_allocator_mode_hybrid();
        rtoptions.set_allocator_mode_hybrid(false);
        MeshDeviceSingleCardBufferFixture::SetUp();
    }

    void TearDown() override {
        MeshDeviceSingleCardBufferFixture::TearDown();
        MetalContext::instance().rtoptions().set_allocator_mode_hybrid(previous_allocator_mode_hybrid_);
    }

private:
    bool previous_allocator_mode_hybrid_ = false;
};

// Without HYBRID mode an allocator has no per-core allocators, and a refusal still names the occupant.
TEST_F(AddressedAllocationLockstepModeTest, RefusalNamesTheOccupant) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    ASSERT_NE(device->allocator_impl()->get_config().allocator_mode, AllocatorMode::HYBRID);
    auto occupant = create(device, two_core_args(/*per_core_allocation=*/false), 2);

    auto args = two_core_args(/*per_core_allocation=*/false);
    addressed::set_allocation_address(args, occupant->address());
    const std::string error = error_of([&] { create(device, args, 2); });

    EXPECT_TRUE(contains(error, fmt::format("buffer {} at [{:#x}", occupant->unique_id(), occupant->address())))
        << error;
}

// Without HYBRID mode a chip mirrors none of the MeshBuffers over it. A placement at a given address through any of its
// allocators (its own, and every mesh's spanning it) is refused where another holds L1.
TEST_F(AddressedAllocationLockstepModeTest, PlacementAvoidsAnotherAllocatorsL1) {
    auto& mesh = *this->devices_[0];
    auto submesh = mesh.create_submesh(distributed::MeshShape(1, 1));
    auto* device = mesh.impl().get_devices()[0];
    const DeviceAddr base = pipe_space_l1(mesh);

    {
        auto held = l1_at(device, base);
        const std::string held_by = fmt::format("buffer {} at [{:#x}", held->unique_id(), base);
        const std::string mesh_error = error_of([&] { l1_at(mesh, base); });
        EXPECT_TRUE(contains(mesh_error, held_by)) << mesh_error;
        const std::string submesh_error = error_of([&] { l1_at(*submesh, base); });
        EXPECT_TRUE(contains(submesh_error, held_by)) << submesh_error;
    }
    {
        auto held = l1_at(*submesh, base);
        const std::string held_by = fmt::format("buffer {} at [{:#x}", held->unique_id().value(), base);
        const std::string mesh_error = error_of([&] { l1_at(mesh, base); });
        EXPECT_TRUE(contains(mesh_error, held_by)) << mesh_error;
        EXPECT_TRUE(contains(mesh_error, fmt::format("on every bank of mesh {}", submesh->id()))) << mesh_error;
        const std::string device_error = error_of([&] { l1_at(device, base); });
        EXPECT_TRUE(contains(device_error, held_by)) << device_error;
    }
    {
        auto held = l1_at(mesh, base);
        const std::string held_by = fmt::format("buffer {} at [{:#x}", held->unique_id().value(), base);
        const std::string submesh_error = error_of([&] { l1_at(*submesh, base); });
        EXPECT_TRUE(contains(submesh_error, held_by)) << submesh_error;
    }
    EXPECT_EQ(l1_at(device, base)->address(), base);
    EXPECT_EQ(l1_at(*submesh, base)->address(), base);
    EXPECT_EQ(l1_at(mesh, base)->address(), base);
}

// The same for a pipe's persistent L1, which is placed after the others.
TEST_F(AddressedAllocationLockstepModeTest, PipeSpaceAvoidsAnotherAllocatorsL1) {
    auto& mesh = *this->devices_[0];
    auto submesh = mesh.create_submesh(distributed::MeshShape(1, 1));
    auto* device = mesh.impl().get_devices()[0];
    const DeviceAddr base = pipe_space_l1(mesh);

    {
        auto held = l1_at(device, base);
        const std::string error = error_of([&] { pipe_space_on(mesh); });
        EXPECT_TRUE(contains(error, "overlaps an existing L1 allocation")) << error;
    }
    {
        auto held = l1_at(*submesh, base);
        const std::string error = error_of([&] { pipe_space_on(mesh); });
        EXPECT_TRUE(contains(error, "overlaps an existing L1 allocation")) << error;
    }
    EXPECT_NO_THROW(pipe_space_on(mesh));
}

TEST_F(AddressedAllocationLockstepModeTest, ConcurrentPlacementsTakeARangeOnce) {
    auto& mesh = *this->devices_[0];
    auto submesh = mesh.create_submesh(distributed::MeshShape(1, 1));
    const DeviceAddr base = pipe_space_l1(mesh);
    const auto crowded = crowded_mesh_over(
        mesh, [](IDevice* on) { return create(on, two_core_args(/*per_core_allocation=*/false), 2); });

    const auto on_mesh = [&] { return l1_at(static_cast<IDevice*>(&mesh), base); };
    const auto on_submesh = [&] { return l1_at(static_cast<IDevice*>(submesh.get()), base); };
    EXPECT_EQ(place_concurrently(on_mesh, on_submesh), kOneEachRound);
}

// DRAM at a given address needs no HYBRID mode.
TEST_F(AddressedAllocationLockstepModeTest, DramBufferTakesTheGivenAddress) {
    auto& mesh = *this->devices_[0];
    ASSERT_NE(mesh.allocator_impl()->get_config().allocator_mode, AllocatorMode::HYBRID);
    const DeviceAddr base = dram_on(mesh, 2)->address();
    auto held = dram_on(mesh, 1, base + kPage);
    EXPECT_EQ(held->address(), base + kPage);

    const std::string error = error_of([&] { dram_on(mesh, 2, base); });
    EXPECT_TRUE(contains(error, fmt::format("buffer {} at [{:#x}", held->unique_id().value(), base + kPage))) << error;
}

// The DRAM report needs no HYBRID mode.
TEST_F(AddressedAllocationLockstepModeTest, DramAllocationsAreReported) {
    auto& mesh = *this->devices_[0];
    auto buffer = dram_on(mesh, 1);
    const auto at_buffer = dram_allocations_at(mesh, buffer->address());
    ASSERT_EQ(at_buffer.size(), 1u);
    EXPECT_EQ(at_buffer[0].mesh_id, mesh.id());
    EXPECT_EQ(at_buffer[0].buffer_id, buffer->unique_id());
}

// One MeshDevice over every chip of the system mesh, with the HYBRID allocator.
class AddressedAllocationSystemMeshTest : public MeshDeviceFixtureBase {
protected:
    AddressedAllocationSystemMeshTest() : MeshDeviceFixtureBase(Config{.allow_slow_dispatch = true}) {}

    void SetUp() override {
        setenv("TT_METAL_ALLOCATOR_MODE_HYBRID", "1", /*overwrite=*/1);
        auto& rtoptions = MetalContext::instance().rtoptions();
        previous_allocator_mode_hybrid_ = rtoptions.get_allocator_mode_hybrid();
        rtoptions.set_allocator_mode_hybrid(true);
        MeshDeviceFixtureBase::SetUp();
    }

    void TearDown() override {
        MeshDeviceFixtureBase::TearDown();
        unsetenv("TT_METAL_ALLOCATOR_MODE_HYBRID");
        MetalContext::instance().rtoptions().set_allocator_mode_hybrid(previous_allocator_mode_hybrid_);
    }

private:
    bool previous_allocator_mode_hybrid_ = false;
};

// Another mesh's MeshBuffer, mirrored on each device of a mesh, is named once in that mesh's refusal.
TEST_F(AddressedAllocationSystemMeshTest, RefusalNamesAMeshBufferMirroredOnEveryDeviceOnce) {
    auto mesh = this->get_mesh_device();
    if (mesh->get_devices().size() < 2) {
        GTEST_SKIP() << "Needs a mesh of two devices or more";
    }
    auto submesh = mesh->create_submesh(mesh->shape());
    auto lockstep_on = [](distributed::MeshDevice& on, std::optional<DeviceAddr> address) {
        auto args = two_core_args(/*per_core_allocation=*/false);
        if (address.has_value()) {
            addressed::set_allocation_address(args, *address);
        }
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = 2 * kPage},
            distributed::DeviceLocalBufferConfig{
                .page_size = kPage, .buffer_type = BufferType::L1, .sharding_args = args},
            &on);
    };

    auto held = lockstep_on(*submesh, std::nullopt);
    const std::string error = error_of([&] { lockstep_on(*mesh, held->address()); });
    ASSERT_TRUE(contains(error, "Cannot allocate L1")) << error;
    const std::string clause =
        fmt::format("MeshBuffer {}'s lockstep allocation at [{:#x}", held->unique_id().value(), held->address());
    size_t named = 0;
    for (size_t at = error.find(clause); at != std::string::npos; at = error.find(clause, at + clause.size())) {
        named++;
    }
    EXPECT_EQ(named, 1u) << error;
}

}  // namespace tt::tt_metal
