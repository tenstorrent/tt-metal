// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/buffers/buffer_impl.hpp"
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "impl/internal/service/service_core_manager.hpp"
#include "impl/internal/service/service_core_manager_impl.hpp"
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "impl/allocator/allocator.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/llrt.hpp"
#include "llrt/tt_cluster.hpp"
#include "mesh_dispatch_fixture.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal::distributed::test {

// Base fixture: arch guard on top of MeshDispatchFixture.
class ServiceCoreFixture : public tt::tt_metal::MeshDispatchFixture {
protected:
    void SetUp() override {
        MeshDispatchFixture::SetUp();
        const auto& cluster = MetalContext::instance().get_cluster();
        if (!cluster.is_ubb_galaxy() && cluster.arch() != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "Service-core APIs require BH or UBB Galaxy.";
        }
    }
};

// For tests that require Fast Dispatch mode.
class ServiceCoreFdFixture : public ServiceCoreFixture {
protected:
    void SetUp() override {
        ServiceCoreFixture::SetUp();
        if (this->slow_dispatch_) {
            GTEST_SKIP() << "This test requires Fast Dispatch mode.";
        }
    }
};

// Per-core Allocator sanity check: verify alignment, non-overlap, bytes_available accounting, and deallocation
TEST_F(ServiceCoreFdFixture, ServiceCoreAllocatorCorrectness) {
    auto& mesh_device = this->devices_[0];
    Device* device = mesh_device->impl().get_device(MeshCoordinate(0, 0));

    auto claimable = MetalContext::instance().get_service_core_manager().get_claimable_cores(device);
    CoreCoord core = claimable[0];
    MetalContext::instance().get_service_core_manager().claim(device, {core});

    const DeviceAddr dram_align = MetalContext::instance().hal().get_alignment(HalMemType::DRAM);

    const std::vector<size_t> sizes = {64, 128, 32, 256};
    std::vector<DeviceAddr> addrs;
    size_t initial_available = MetalContext::instance().get_service_core_manager().bytes_available(device, core);

    for (size_t sz : sizes) {
        DeviceAddr addr = MetalContext::instance().get_service_core_manager().allocate_l1(device, core, sz);
        EXPECT_EQ(addr % dram_align, 0u) << "Allocation not DRAM-aligned";
        addrs.push_back(addr);
    }

    // No pair of allocations should overlap.
    for (size_t i = 0; i < addrs.size(); i++) {
        for (size_t j = i + 1; j < addrs.size(); j++) {
            DeviceAddr a_start = addrs[i], a_end = addrs[i] + sizes[i];
            DeviceAddr b_start = addrs[j], b_end = addrs[j] + sizes[j];
            EXPECT_TRUE(a_end <= b_start || b_end <= a_start) << "Allocations " << i << " and " << j << " overlap";
        }
    }

    size_t after_alloc = MetalContext::instance().get_service_core_manager().bytes_available(device, core);
    EXPECT_LT(after_alloc, initial_available);

    MetalContext::instance().get_service_core_manager().deallocate_l1(device, core, addrs[1]);
    size_t after_dealloc = MetalContext::instance().get_service_core_manager().bytes_available(device, core);
    EXPECT_GT(after_dealloc, after_alloc);

    // OOM: requesting more than the full L1 space must TT_FATAL.
    constexpr size_t k1p5MB = 1536 * 1024;
    EXPECT_THROW(
        MetalContext::instance().get_service_core_manager().allocate_l1(device, core, k1p5MB), std::runtime_error);

    MetalContext::instance().get_service_core_manager().release(device, {core});
}

// A sharded L1 buffer may live on a claimed service core. Such a core has L1 but no allocator
// bank -- it is a dispatch-column core, outside the compute grid -- and buffer construction
// validates shard cores against the bank map, so it has to ask ServiceCoreManager before rejecting
// one. This is how MeshSocket places its config buffer (see create_socket_config_buffer), which
// then reserves that span via reserve_l1_to_top so the two allocators stay disjoint.
TEST_F(ServiceCoreFdFixture, ServiceCoreShardedL1BufferOnClaimedCore) {
    auto& mesh_device = this->devices_[0];
    Device* device = mesh_device->impl().get_device(MeshCoordinate(0, 0));

    auto claimable = MetalContext::instance().get_service_core_manager().get_claimable_cores(device);
    const CoreCoord core = claimable[0];
    ASSERT_FALSE(device->allocator_impl()->has_bank(BufferType::L1, core))
        << "a claimable dispatch-column core is not expected to own an L1 bank";

    constexpr uint32_t kPageSize = 1024;
    const BufferShardingArgs sharding_args(
        ShardSpecBuffer(
            CoreRangeSet(CoreRange(core, core)),
            {1, kPageSize / sizeof(uint32_t)},
            ShardOrientation::ROW_MAJOR,
            {1, 1},
            {1, kPageSize / sizeof(uint32_t)}),
        TensorMemoryLayout::WIDTH_SHARDED);

    // Unclaimed, it is just a core the allocator knows nothing about.
    auto create_buffer = [&] {
        return BufferImpl::create(device, kPageSize, kPageSize, BufferType::L1, sharding_args);
    };
    EXPECT_ANY_THROW(create_buffer());

    MetalContext::instance().get_service_core_manager().claim(device, {core});
    EXPECT_NO_THROW(create_buffer());
    MetalContext::instance().get_service_core_manager().release(device, {core});

    // Released, it is rejected again -- the exception is the claim, not the coordinate.
    EXPECT_ANY_THROW(create_buffer());
}

// The same exception reached through MeshBuffer::create(), which is how every socket path actually
// builds its config buffer. Without an explicit address the backing buffer is constructed against
// the MeshDevice itself (mesh_buffer.cpp:149), so this covers the flatten-and-union branch of the
// validation that the device-local case above cannot reach; initialize_device_buffers() then
// re-validates the same shard spec per coordinate, against that coordinate's own device.
//
// Buffer shape mirrors create_socket_config_buffer() with one core, so what is under test is the
// claim lookup rather than an incidental layout difference.
TEST_F(ServiceCoreFdFixture, ServiceCoreShardedL1MeshBufferOnClaimedCore) {
    auto& mesh_device = this->devices_[0];
    const auto devices = mesh_device->impl().get_devices();
    auto& svc = MetalContext::instance().get_service_core_manager();

    // One coordinate for the whole mesh: MeshBuffer applies a single shard spec on every device, so
    // the core has to be claimable -- and claimed -- on all of them.
    const CoreCoord core = svc.get_claimable_cores(devices[0]).front();
    for (Device* device : devices) {
        const auto claimable = svc.get_claimable_cores(device);
        if (std::find(claimable.begin(), claimable.end(), core) == claimable.end()) {
            GTEST_SKIP() << "service core " << core.str() << " is not claimable on device " << device->id()
                         << "; a mesh-wide shard spec needs one coordinate valid everywhere";
        }
    }

    constexpr uint32_t kPageSize = 1024;
    const DeviceLocalBufferConfig local_config{
        .page_size = kPageSize,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(
            ShardSpecBuffer(CoreRangeSet(CoreRange(core, core)), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = std::nullopt,
        .sub_device_id = std::nullopt,
    };
    const ReplicatedBufferConfig mesh_config{.size = kPageSize};

    // Unclaimed, it is just a core the allocator knows nothing about.
    EXPECT_ANY_THROW(MeshBuffer::create(mesh_config, local_config, mesh_device.get()));

    for (Device* device : devices) {
        svc.claim(device, {core});
    }
    EXPECT_NO_THROW(MeshBuffer::create(mesh_config, local_config, mesh_device.get()));
    for (Device* device : devices) {
        svc.release(device, {core});
    }

    // Released, it is rejected again -- the exception is the claim, not the coordinate.
    EXPECT_ANY_THROW(MeshBuffer::create(mesh_config, local_config, mesh_device.get()));
}

}  // namespace tt::tt_metal::distributed::test
