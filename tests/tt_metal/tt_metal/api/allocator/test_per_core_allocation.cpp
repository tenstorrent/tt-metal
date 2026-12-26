// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Integration tests for per-core L1 allocation via experimental::per_core_allocation.
// These tests require a real device (slow dispatch).

#include "impl/buffers/buffer_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "tests/tt_metal/tt_metal/api/allocator/hybrid_allocator_fixture.hpp"
#include <tt-metalium/experimental/per_core_allocation/allocator_state.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/global_semaphore.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "tests/tt_metal/tt_metal/common/device_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/sockets/hd_socket_descriptor.hpp>
#include <internal/mesh_device.hpp>
#include "tt_metal/hw/inc/hostdev/socket.h"
#include "tt_metal/llrt/tt_cluster.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal {

namespace per_core = experimental::per_core_allocation;

// The fixture is shared with test_range_lockstep_allocation.cpp; the name is kept so the
// existing test ids do not move.
using PerCoreAllocationTest = HybridAllocatorTest;

static constexpr DeviceAddr PAGE_SIZE = HYBRID_TEST_PAGE_SIZE;

TEST_F(PerCoreAllocationTest, BasicPerCoreAllocation) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    auto compute_grid = device->compute_with_storage_grid_size();
    uint32_t num_cores = static_cast<uint32_t>(std::min<size_t>(4, compute_grid.x));
    ASSERT_GE(num_cores, 2u) << "Need at least 2 compute cores";

    CoreRange core_range(CoreCoord(0, 0), CoreCoord(num_cores - 1, 0));
    std::array<uint32_t, 2> shard_shape = {32, 32};
    std::array<uint32_t, 2> page_shape = {32, 32};
    std::array<uint32_t, 2> tensor2d_shape = {num_cores, 1};

    ShardSpecBuffer shard_spec(
        CoreRangeSet(core_range), shard_shape, ShardOrientation::ROW_MAJOR, page_shape, tensor2d_shape);

    DeviceAddr total_size = PAGE_SIZE * num_cores;

    auto shard_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(shard_args, true);

    auto buf = BufferImpl::create(device, total_size, PAGE_SIZE, BufferType::L1, shard_args);

    ASSERT_TRUE(per_core::is_per_core_allocation(*buf));

    // Verify each core has an address within L1 range
    auto cores = corerange_to_cores(CoreRangeSet(core_range), std::nullopt, true);
    for (uint32_t i = 0; i < num_cores; i++) {
        auto addr = per_core::get_per_core_address(*buf, cores[i]);
        EXPECT_GT(addr, 0u) << "Core " << i << " address should be non-zero (above L1 base)";
        EXPECT_LT(addr, device->l1_size_per_core()) << "Core " << i << " address exceeds L1 size";
    }
}

TEST_F(PerCoreAllocationTest, TensorAccessorArgsRejectsPerCoreBuffer) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    NodeRange node_range(NodeCoord(0, 0), NodeCoord(1, 0));
    ShardSpecBuffer shard_spec(NodeRangeSet(node_range), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1});

    auto per_core_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    per_core::set_per_core_allocation(per_core_args, true);
    auto per_core_buf = BufferImpl::create(device, 2 * PAGE_SIZE, PAGE_SIZE, BufferType::L1, per_core_args);
    auto lockstep_buf = BufferImpl::create(
        device,
        2 * PAGE_SIZE,
        PAGE_SIZE,
        BufferType::L1,
        BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED));

    EXPECT_THROW(TensorAccessorArgs{*per_core_buf}, std::runtime_error);
    EXPECT_NO_THROW(TensorAccessorArgs{*lockstep_buf});

    // The MeshBuffer constructor, which MeshTensor ops go through, reads the reference device buffer.
    auto per_core_mesh_buf = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = 2 * PAGE_SIZE},
        distributed::DeviceLocalBufferConfig{
            .page_size = PAGE_SIZE, .buffer_type = BufferType::L1, .sharding_args = per_core_args},
        this->devices_[0].get());
    EXPECT_THROW(TensorAccessorArgs{*per_core_mesh_buf}, std::runtime_error);
}

TEST_F(PerCoreAllocationTest, PerCoreAndLockstepCoexist) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    auto compute_grid = device->compute_with_storage_grid_size();
    uint32_t num_cores = static_cast<uint32_t>(std::min<size_t>(4, compute_grid.x));
    ASSERT_GE(num_cores, 2u);

    CoreRange core_range(CoreCoord(0, 0), CoreCoord(num_cores - 1, 0));
    std::array<uint32_t, 2> shard_shape = {32, 32};
    std::array<uint32_t, 2> page_shape = {32, 32};
    std::array<uint32_t, 2> tensor2d_shape = {num_cores, 1};

    ShardSpecBuffer shard_spec(
        CoreRangeSet(core_range), shard_shape, ShardOrientation::ROW_MAJOR, page_shape, tensor2d_shape);

    DeviceAddr total_size = 2 * PAGE_SIZE * num_cores;

    // Create per-core buffer
    auto shard_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(shard_args, true);
    auto per_core_buf = BufferImpl::create(device, total_size, PAGE_SIZE, BufferType::L1, shard_args);

    // Create lockstep buffer on same cores
    auto lockstep_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    auto lockstep_buf = BufferImpl::create(device, total_size, PAGE_SIZE, BufferType::L1, lockstep_args);

    // Both should be allocated successfully
    EXPECT_TRUE(per_core_buf->is_allocated());
    EXPECT_TRUE(lockstep_buf->is_allocated());

    // Lockstep address should not overlap any per-core address
    auto lockstep_addr = lockstep_buf->address();
    auto cores = corerange_to_cores(CoreRangeSet(core_range), std::nullopt, true);
    for (uint32_t i = 0; i < num_cores; i++) {
        auto pc_addr = per_core::get_per_core_address(*per_core_buf, cores[i]);
        EXPECT_NE(lockstep_addr, pc_addr) << "Lockstep address overlaps per-core address at core " << i;
    }
}

// Guards against over-reserving L1 for small pages. Rounding every page up to the allocator's minimum allocation
// size (the DRAM alignment) would reserve several times the L1 the buffer uses.
TEST_F(PerCoreAllocationTest, LockstepSmallPagesReserveL1AlignedSize) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    const auto& allocator = device->allocator_impl();
    // The smallest page, laid out at the L1 alignment.
    const DeviceAddr page_size = allocator->get_alignment(BufferType::L1);
    const DeviceAddr min_allocation_size = allocator->get_alignment(BufferType::DRAM);
    if (page_size >= min_allocation_size) {
        GTEST_SKIP() << "L1 alignment is not finer than DRAM alignment";
    }
    constexpr DeviceAddr PAGES_PER_BANK = 4;
    const uint32_t num_banks = allocator->get_num_banks(BufferType::L1);
    const DeviceAddr size = num_banks * PAGES_PER_BANK * page_size;

    // Two top-down buffers sit back to back, so their distance is what one of them reserves per bank.
    auto upper = BufferImpl::create(device, size, page_size, BufferType::L1, std::nullopt, /*bottom_up=*/false);
    auto lower = BufferImpl::create(device, size, page_size, BufferType::L1, std::nullopt, /*bottom_up=*/false);

    // The pages take PAGES_PER_BANK * page_size per bank, rounded up once to the minimum allocation size. Rounding
    // every page instead would reserve the larger PAGES_PER_BANK * min_allocation_size.
    EXPECT_EQ(upper->address() - lower->address(), tt::round_up(PAGES_PER_BANK * page_size, min_allocation_size));
}

TEST_F(PerCoreAllocationTest, PerCoreSkipsPersistentL1OnSameCore) {
    ASSERT_GE(this->devices_[0]->compute_with_storage_grid_size().x, 2);

    auto* mesh_device = this->devices_[0].get();
    const CoreCoord sender(0, 0);
    const CoreCoord receiver(1, 0);
    auto space = experimental::CreatePrefetcherPipeSpace(
        mesh_device->mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = CoreRangeSet(CoreRange(sender)),
            .receiver_domain = CoreRangeSet(CoreRange(receiver)),
            .ring_size = 1024,
            .max_receivers_per_pipe = 1,
        });
    auto pipe = space.create_pipe(sender, CoreRangeSet(CoreRange(receiver)));

    const CoreRangeSet pipe_cores = CoreRangeSet(CoreRange(sender, receiver));
    ShardSpecBuffer shard_spec(pipe_cores, {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1});
    auto shard_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(shard_args, true);
    // Allocate through the MeshDevice allocator that owns the pipe's persistent L1.
    auto buf = BufferImpl::create(mesh_device, 2 * PAGE_SIZE, PAGE_SIZE, BufferType::L1, shard_args);

    const DeviceAddr per_core_size = buf->aligned_size_per_bank();
    const DeviceAddr ring_begin = pipe.buffer_address();
    const DeviceAddr ring_end = ring_begin + pipe.ring_size();
    const DeviceAddr config_begin = pipe.config_address();
    const DeviceAddr config_end = config_begin + pipe.config_page_size();
    auto overlaps = [](DeviceAddr addr, DeviceAddr size, DeviceAddr begin, DeviceAddr end) {
        return addr < end && addr + size > begin;
    };
    for (const auto& core : corerange_to_cores(pipe_cores)) {
        const DeviceAddr addr = per_core::get_per_core_address(*buf, core);
        EXPECT_FALSE(overlaps(addr, per_core_size, ring_begin, ring_end))
            << "per-core L1 overlaps PrefetcherPipe ring on " << core.str();
        EXPECT_FALSE(overlaps(addr, per_core_size, config_begin, config_end))
            << "per-core L1 overlaps PrefetcherPipe config on " << core.str();
    }
}

TEST_F(PerCoreAllocationTest, DeallocationFreesPerCoreSpace) {
    auto* device = this->devices_[0]->impl().get_devices()[0];
    auto compute_grid = device->compute_with_storage_grid_size();
    uint32_t num_cores = static_cast<uint32_t>(std::min<size_t>(4, compute_grid.x));
    ASSERT_GE(num_cores, 2u);

    CoreRange core_range(CoreCoord(0, 0), CoreCoord(num_cores - 1, 0));
    std::array<uint32_t, 2> shard_shape = {32, 32};
    std::array<uint32_t, 2> page_shape = {32, 32};
    std::array<uint32_t, 2> tensor2d_shape = {num_cores, 1};

    ShardSpecBuffer shard_spec(
        CoreRangeSet(core_range), shard_shape, ShardOrientation::ROW_MAJOR, page_shape, tensor2d_shape);

    DeviceAddr total_size = 2 * PAGE_SIZE * num_cores;

    auto shard_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(shard_args, true);

    // Create and destroy a buffer
    {
        auto buf1 = BufferImpl::create(device, total_size, PAGE_SIZE, BufferType::L1, shard_args);
        EXPECT_TRUE(per_core::is_per_core_allocation(*buf1));
        // buf1 destroyed here, freeing per-core allocations
    }

    // Create another buffer on same cores — should succeed (space was freed)
    auto buf2 = BufferImpl::create(device, total_size, PAGE_SIZE, BufferType::L1, shard_args);
    EXPECT_TRUE(per_core::is_per_core_allocation(*buf2));
    EXPECT_TRUE(buf2->is_allocated());
}

// ================== Per-core socket data-buffer allocation (Phase B) ==================
// Exercises SocketMemoryConfig{..., per_core_allocation=true}: the receiver FIFO should be allocated with the
// per-core allocator (only on the receiver connection core) instead of lockstep across every worker core, and
// the handshake metadata should carry that per-core address.

namespace {

// Builds a single-connection, single-device (md == md) per-core socket on the fixture's first unit mesh.
std::pair<distributed::MeshSocket, distributed::MeshSocket> make_per_core_socket(
    const std::shared_ptr<distributed::MeshDevice>& md,
    const CoreCoord& sender_core,
    const CoreCoord& receiver_core,
    uint32_t fifo_size) {
    distributed::SocketConnection connection(
        distributed::MeshCoreCoord(distributed::MeshCoordinate(0, 0), sender_core),
        distributed::MeshCoreCoord(distributed::MeshCoordinate(0, 0), receiver_core));
    distributed::SocketMemoryConfig mem_config(
        BufferType::L1,
        fifo_size,
        /*sender_sub_device=*/std::nullopt,
        /*receiver_sub_device=*/std::nullopt,
        /*per_core_allocation=*/true);
    distributed::SocketConfig socket_config({connection}, mem_config);
    return distributed::MeshSocket::create_socket_pair(md, md, socket_config);
}

}  // namespace

TEST_F(PerCoreAllocationTest, PerCoreSocketDataBufferPlacement) {
    auto md = this->devices_[0];

    const CoreCoord sender_core(0, 0);
    const CoreCoord receiver_core(0, 1);
    const uint32_t fifo_size = 2048;

    auto [send_socket, recv_socket] = make_per_core_socket(md, sender_core, receiver_core, fifo_size);

    auto data_buffer = recv_socket.get_data_buffer();
    ASSERT_TRUE(per_core::is_per_core_allocation(*data_buffer));

    // The FIFO occupies L1 only on the receiver core, at a valid per-core address.
    auto pc_addr = per_core::get_per_core_address(*data_buffer, distributed::MeshCoordinate(0, 0), receiver_core);
    EXPECT_GT(pc_addr, 0u) << "Receiver per-core address should be above the L1 base";
    EXPECT_LT(pc_addr, md->l1_size_per_core()) << "Receiver per-core address exceeds L1 size";

    // The FIFO sits on one core of one device, so its mesh-level address is that core's address.
    EXPECT_EQ(data_buffer->address(), pc_addr);
}

TEST_F(PerCoreAllocationTest, PerCoreSocketCoexistsWithLockstep) {
    auto md = this->devices_[0];
    auto* device = md->impl().get_devices()[0];

    const CoreCoord sender_core(0, 0);
    const CoreCoord receiver_core(0, 1);
    const uint32_t fifo_size = 2048;

    auto [send_socket, recv_socket] = make_per_core_socket(md, sender_core, receiver_core, fifo_size);
    auto pc_addr = per_core::get_per_core_address(
        *recv_socket.get_data_buffer(), distributed::MeshCoordinate(0, 0), receiver_core);

    // A subsequent lockstep L1 buffer spanning the receiver core must not alias the per-core socket FIFO.
    CoreRange grid(CoreCoord(0, 0), CoreCoord(1, 0));
    ShardSpecBuffer shard_spec(CoreRangeSet(grid), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1});
    auto lockstep_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    auto lockstep_buf = BufferImpl::create(device, 2 * PAGE_SIZE, PAGE_SIZE, BufferType::L1, lockstep_args);
    EXPECT_TRUE(lockstep_buf->is_allocated());
    EXPECT_NE(lockstep_buf->address(), pc_addr) << "Lockstep buffer aliases the per-core socket FIFO";
}

TEST_F(PerCoreAllocationTest, PerCoreSocketConfigMetadataUsesPerCoreAddress) {
    auto md = this->devices_[0];

    const CoreCoord sender_core(0, 0);
    const CoreCoord receiver_core(0, 1);
    const uint32_t fifo_size = 2048;

    auto [send_socket, recv_socket] = make_per_core_socket(md, sender_core, receiver_core, fifo_size);
    auto pc_addr = per_core::get_per_core_address(
        *recv_socket.get_data_buffer(), distributed::MeshCoordinate(0, 0), receiver_core);

    // The receiver's on-device config must point read_ptr/fifo_addr at the receiver core's per-core address.
    std::vector<receiver_socket_md> recv_config_readback;
    distributed::ReadShard(
        md->mesh_command_queue(0),
        recv_config_readback,
        recv_socket.get_config_buffer(),
        distributed::MeshCoordinate(0, 0));
    ASSERT_EQ(recv_config_readback.size(), 1u);
    EXPECT_EQ(recv_config_readback[0].fifo_addr, pc_addr);
    EXPECT_EQ(recv_config_readback[0].read_ptr, pc_addr);
    EXPECT_EQ(recv_config_readback[0].fifo_total_size, fifo_size);

    // The sender's downstream_fifo_addr must match the same per-core address.
    std::vector<uint8_t> sender_config_bytes;
    distributed::ReadShard(
        md->mesh_command_queue(0),
        sender_config_bytes,
        send_socket.get_config_buffer(),
        distributed::MeshCoordinate(0, 0));
    ASSERT_GE(sender_config_bytes.size(), sizeof(sender_socket_md));
    sender_socket_md sender_md{};
    std::memcpy(&sender_md, sender_config_bytes.data(), sizeof(sender_socket_md));
    EXPECT_EQ(sender_md.downstream_fifo_addr, pc_addr);
    EXPECT_EQ(sender_md.downstream_fifo_total_size, fifo_size);
}

// ================== Per-core H2D socket FIFO (Phase C) ==================
// In HYBRID mode the receiver FIFO is allocated per-core rather than reserving fifo_size on every
// worker core. A per-core buffer has no lockstep address(), so reading address() would silently
// point the host at the L1 base; data_buffer_ is private, so these assert via the public surfaces.

namespace {

// The FIFO base must stay aligned to this, and fifo_size must be a multiple of it (ctor TT_FATAL).
uint32_t h2d_host_alignment() { return MetalContext::instance().hal().get_alignment(HalMemType::HOST); }

// Why per-core H2D sockets can't run here, or nullopt when they can.
std::optional<std::string> per_core_h2d_skip_reason(const std::shared_ptr<distributed::MeshDevice>& md) {
    // The allocator mode is latched at the first MetalContext construction, so skip loudly rather
    // than assert per-core properties against a silently-LOCKSTEP device.
    if (!MetalContext::instance().rtoptions().get_allocator_mode_hybrid()) {
        return "HYBRID allocator mode is not active in this process (it is latched at the first "
               "MetalContext construction); run this binary with TT_METAL_ALLOCATOR_MODE_HYBRID=1";
    }
    if (!experimental::GetMemoryPinningParameters(*md).can_map_to_noc) {
        return "Mapping host memory to NOC is not supported on this system";
    }
    return std::nullopt;
}

// Reads the receiver_socket_md the socket wrote to the receiver core's L1 config buffer.
receiver_socket_md read_h2d_receiver_config(
    const std::shared_ptr<distributed::MeshDevice>& md,
    const distributed::H2DSocket& socket,
    const distributed::MeshCoreCoord& recv_core) {
    receiver_socket_md config{};
    const auto& cluster = MetalContext::instance().get_cluster();
    const auto virtual_core = md->worker_core_from_logical_core(recv_core.core_coord);
    cluster.read_core(
        &config,
        sizeof(config),
        tt_cxy_pair(internal::get_device(*md, recv_core.device_coord)->id(), virtual_core),
        socket.get_config_buffer_address());
    return config;
}

}  // namespace

// The FIFO base handed to the host must be a real per-core L1 address. Under the lockstep-address
// bug this is align(0) == 0, so the assertion below is the direct regression guard.
TEST_F(PerCoreAllocationTest, H2DSocketPerCoreFifoBaseIsAPerCoreAddress) {
    auto md = this->devices_[0];
    if (auto reason = per_core_h2d_skip_reason(md)) {
        GTEST_SKIP() << *reason;
    }

    const uint32_t fifo_size = 4 * h2d_host_alignment();
    const distributed::MeshCoreCoord recv_core(distributed::MeshCoordinate(0, 0), CoreCoord(0, 1));
    distributed::H2DSocket socket(md, recv_core, BufferType::L1, fifo_size, distributed::H2DMode::HOST_PUSH);

    const auto desc = socket.populate_descriptor();
    EXPECT_GT(desc.aligned_data_buf_start, 0u)
        << "FIFO base is 0 — a per-core buffer has no lockstep address(), so the host would push to the L1 base";
    EXPECT_LT(desc.aligned_data_buf_start, md->l1_size_per_core()) << "FIFO base exceeds L1 size";
    EXPECT_EQ(desc.aligned_data_buf_start % h2d_host_alignment(), 0u) << "FIFO base must stay PCIe-aligned";
    EXPECT_EQ(desc.fifo_size, fifo_size);
}

// The on-device config the receiver kernel reads must point at the same per-core address, or the
// kernel drains from one place while the host writes to another.
TEST_F(PerCoreAllocationTest, H2DSocketPerCoreConfigMetadataUsesPerCoreAddress) {
    auto md = this->devices_[0];
    if (auto reason = per_core_h2d_skip_reason(md)) {
        GTEST_SKIP() << *reason;
    }

    const uint32_t fifo_size = 4 * h2d_host_alignment();
    const distributed::MeshCoreCoord recv_core(distributed::MeshCoordinate(0, 0), CoreCoord(0, 1));
    distributed::H2DSocket socket(md, recv_core, BufferType::L1, fifo_size, distributed::H2DMode::HOST_PUSH);

    const auto desc = socket.populate_descriptor();
    const auto config = read_h2d_receiver_config(md, socket, recv_core);
    EXPECT_EQ(config.fifo_addr, desc.aligned_data_buf_start);
    EXPECT_EQ(config.read_ptr, desc.aligned_data_buf_start);
    EXPECT_EQ(config.fifo_total_size, fifo_size);
}

// A lockstep L1 buffer spanning the receiver core must not overlap the per-core FIFO. MeshBuffer
// mirrors every lockstep L1 allocation into each device's per-core allocator precisely so this
// holds; compare RANGES, since a per-core FIFO sitting just below a lockstep base still corrupts.
TEST_F(PerCoreAllocationTest, H2DSocketPerCoreFifoDoesNotAliasLockstep) {
    auto md = this->devices_[0];
    if (auto reason = per_core_h2d_skip_reason(md)) {
        GTEST_SKIP() << *reason;
    }
    auto* device = md->impl().get_devices()[0];

    const uint32_t fifo_size = 4 * h2d_host_alignment();
    const distributed::MeshCoreCoord recv_core(distributed::MeshCoordinate(0, 0), CoreCoord(0, 1));
    distributed::H2DSocket socket(md, recv_core, BufferType::L1, fifo_size, distributed::H2DMode::HOST_PUSH);
    const DeviceAddr fifo_base = socket.populate_descriptor().aligned_data_buf_start;

    // Lockstep buffer over a grid that includes the receiver core.
    CoreRange grid(CoreCoord(0, 0), CoreCoord(0, 1));
    ShardSpecBuffer shard_spec(CoreRangeSet(grid), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1});
    auto lockstep_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    auto lockstep_buf = BufferImpl::create(device, 2 * PAGE_SIZE, PAGE_SIZE, BufferType::L1, lockstep_args);
    ASSERT_TRUE(lockstep_buf->is_allocated());

    const DeviceAddr lockstep_base = lockstep_buf->address();
    const DeviceAddr lockstep_end = lockstep_base + lockstep_buf->aligned_size_per_bank();
    const DeviceAddr fifo_end = fifo_base + fifo_size;
    EXPECT_TRUE(fifo_end <= lockstep_base || lockstep_end <= fifo_base)
        << "per-core FIFO [" << fifo_base << ", " << fifo_end << ") overlaps lockstep buffer [" << lockstep_base << ", "
        << lockstep_end << ")";
}

// ---------- End-to-end ----------
// The receiver kernel drains from receiver_socket.read_ptr, exactly the value init_data_buffer
// computed, so a wrong FIFO base surfaces here as mismatched payload bytes (or a hang).
TEST_F(PerCoreAllocationTest, H2DSocketPerCoreEndToEndTransfer) {
    auto md = this->devices_[0];
    if (auto reason = per_core_h2d_skip_reason(md)) {
        GTEST_SKIP() << *reason;
    }

    const uint32_t page_size = h2d_host_alignment();
    const uint32_t fifo_size = 4 * page_size;   // 4-page FIFO
    const uint32_t data_size = 12 * page_size;  // 12 pages => forces multiple wraps
    const uint32_t num_iterations = 4;
    const distributed::MeshCoreCoord recv_core(distributed::MeshCoordinate(0, 0), CoreCoord(0, 1));

    distributed::H2DSocket socket(md, recv_core, BufferType::L1, fifo_size, distributed::H2DMode::HOST_PUSH);
    socket.set_page_size(page_size);

    // Lockstep landing buffer the receiver kernel writes each drained page into.
    const distributed::ReplicatedBufferConfig landing_config{.size = data_size};
    auto landing_shard =
        ShardSpecBuffer(CoreRangeSet(recv_core.core_coord), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
    const distributed::DeviceLocalBufferConfig landing_local_config{
        .page_size = data_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(landing_shard, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
    };
    auto landing_buffer = distributed::MeshBuffer::create(landing_config, landing_local_config, md.get());

    auto recv_program = CreateProgram(*md);
    CreateKernel(
        recv_program,
        "tests/tt_metal/tt_metal/test_kernels/misc/socket/receiver_worker.cpp",
        recv_core.core_coord,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = {
                static_cast<uint32_t>(socket.get_config_buffer_address()),
                static_cast<uint32_t>(landing_buffer->address()),
                page_size,
                data_size,
                num_iterations,
            }});

    auto workload = distributed::MeshWorkload();
    workload.add_program(distributed::MeshCoordinateRange(recv_core.device_coord), std::move(recv_program));
    distributed::EnqueueMeshWorkload(md->mesh_command_queue(0), workload, false);

    const uint32_t page_size_words = page_size / sizeof(uint32_t);
    const uint32_t num_pages = data_size / page_size;
    std::vector<uint32_t> src(data_size / sizeof(uint32_t));

    const auto& cluster = MetalContext::instance().get_cluster();
    const auto recv_core_virtual = md->worker_core_from_logical_core(recv_core.core_coord);
    for (uint32_t i = 0; i < num_iterations; i++) {
        // Distinct payload per iteration, so a stale-read would not accidentally match.
        std::iota(src.begin(), src.end(), i);
        for (uint32_t p = 0; p < num_pages; p++) {
            socket.write(src.data() + (p * page_size_words), 1);
        }
        socket.barrier();

        std::vector<uint32_t> readback(data_size / sizeof(uint32_t));
        cluster.read_core(
            readback.data(),
            data_size,
            tt_cxy_pair(internal::get_device(*md, recv_core.device_coord)->id(), recv_core_virtual),
            landing_buffer->address());
        EXPECT_EQ(src, readback) << "payload mismatch on iteration " << i;
    }
}

// ================== Occupied-range query ==================

namespace {

bool covers(const per_core::AddressRanges& ranges, DeviceAddr begin, DeviceAddr end) {
    return std::any_of(
        ranges.begin(), ranges.end(), [&](const auto& r) { return r.first <= begin && end <= r.second; });
}

bool overlaps_any(const per_core::AddressRanges& ranges, DeviceAddr begin, DeviceAddr end) {
    return std::any_of(ranges.begin(), ranges.end(), [&](const auto& r) { return r.first < end && begin < r.second; });
}

}  // namespace

// In HYBRID mode a host socket's config buffer is per-core on its endpoint core, like the H2D FIFO.
// A lockstep config buffer would take the same address range out of the L1 of every other core.
TEST_F(PerCoreAllocationTest, H2DSocketConfigBufferIsPerCore) {
    auto md = this->devices_[0];
    if (auto reason = per_core_h2d_skip_reason(md)) {
        GTEST_SKIP() << *reason;
    }
    const distributed::MeshCoordinate coord(0, 0);
    const CoreCoord other_core(0, 0);
    const uint32_t fifo_size = 4 * h2d_host_alignment();
    const distributed::MeshCoreCoord recv_core(coord, CoreCoord(0, 1));
    distributed::H2DSocket socket(md, recv_core, BufferType::L1, fifo_size, distributed::H2DMode::HOST_PUSH);

    const DeviceAddr config_addr = socket.get_config_buffer_address();
    const DeviceAddr config_end = config_addr + sizeof(receiver_socket_md);
    EXPECT_GT(config_addr, 0u) << "a per-core buffer has no lockstep address(), so 0 means the wrong address was read";
    EXPECT_LE(config_end, md->l1_size_per_core());
    EXPECT_EQ(config_addr % MetalContext::instance().hal().get_alignment(HalMemType::L1), 0u);

    EXPECT_TRUE(covers(per_core::get_l1_occupied_ranges(*md, coord, recv_core.core_coord), config_addr, config_end));
    EXPECT_FALSE(overlaps_any(per_core::get_l1_occupied_ranges(*md, coord, other_core), config_addr, config_end))
        << "the config buffer also occupies L1 on a core that is not the receiver core";

    // The metadata the socket wrote must be at the address it reports.
    const auto config = read_h2d_receiver_config(md, socket, recv_core);
    EXPECT_EQ(config.is_h2d, 1u);
    EXPECT_EQ(config.fifo_total_size, fifo_size);
    EXPECT_EQ(config.fifo_addr, socket.populate_descriptor().aligned_data_buf_start);
}

TEST_F(PerCoreAllocationTest, D2HSocketConfigBufferIsPerCore) {
    auto md = this->devices_[0];
    if (auto reason = per_core_h2d_skip_reason(md)) {
        GTEST_SKIP() << *reason;
    }
    const distributed::MeshCoordinate coord(0, 0);
    const CoreCoord other_core(0, 0);
    const uint32_t fifo_size = 4 * h2d_host_alignment();
    const distributed::MeshCoreCoord sender_core(coord, CoreCoord(0, 1));
    distributed::D2HSocket socket(md, sender_core, fifo_size);

    const uint32_t l1_alignment = MetalContext::instance().hal().get_alignment(HalMemType::L1);
    const DeviceAddr config_addr = socket.get_config_buffer_address();
    const DeviceAddr config_end = config_addr + distributed::D2HSocket::required_config_buffer_size(l1_alignment);
    EXPECT_GT(config_addr, 0u) << "a per-core buffer has no lockstep address(), so 0 means the wrong address was read";
    EXPECT_LE(config_end, md->l1_size_per_core());
    EXPECT_EQ(config_addr % l1_alignment, 0u);

    EXPECT_TRUE(covers(per_core::get_l1_occupied_ranges(*md, coord, sender_core.core_coord), config_addr, config_end));
    EXPECT_FALSE(overlaps_any(per_core::get_l1_occupied_ranges(*md, coord, other_core), config_addr, config_end))
        << "the config buffer also occupies L1 on a core that is not the sender core";

    // The metadata the socket wrote must be at the address it reports.
    sender_socket_md config{};
    const auto virtual_core = md->worker_core_from_logical_core(sender_core.core_coord);
    MetalContext::instance().get_cluster().read_core(
        &config,
        sizeof(config),
        tt_cxy_pair(internal::get_device(*md, sender_core.device_coord)->id(), virtual_core),
        socket.get_config_buffer_address());
    EXPECT_EQ(config.is_d2h, 1u);
    EXPECT_EQ(config.num_downstreams, 1u);
    EXPECT_EQ(config.downstream_fifo_total_size, fifo_size);
}

TEST_F(PerCoreAllocationTest, OccupiedRangesCoverLockstepAndPerCore) {
    auto& mesh_device = *this->devices_[0];
    auto* device = mesh_device.get_devices()[0];
    const distributed::MeshCoordinate coord(0, 0);
    ASSERT_GE(device->compute_with_storage_grid_size().x, 3);

    const CoreCoord in_grid(0, 0);
    const CoreCoord out_of_grid(2, 0);
    const auto baseline_in = per_core::get_l1_occupied_ranges(mesh_device, coord, in_grid);
    const auto baseline_out = per_core::get_l1_occupied_ranges(mesh_device, coord, out_of_grid);

    {
        CoreRange core_range(CoreCoord(0, 0), CoreCoord(1, 0));
        ShardSpecBuffer shard_spec(CoreRangeSet(core_range), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1});
        auto per_core_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
        per_core::set_per_core_allocation(per_core_args, true);
        auto per_core_buf = BufferImpl::create(device, 2 * PAGE_SIZE, PAGE_SIZE, BufferType::L1, per_core_args);
        auto lockstep_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
        auto lockstep_buf = BufferImpl::create(device, 2 * PAGE_SIZE, PAGE_SIZE, BufferType::L1, lockstep_args);

        const DeviceAddr size = per_core_buf->aligned_size_per_bank();
        const DeviceAddr per_core_addr = per_core::get_per_core_address(*per_core_buf, in_grid);
        const DeviceAddr lockstep_addr = lockstep_buf->address();

        const auto in = per_core::get_l1_occupied_ranges(mesh_device, coord, in_grid);
        EXPECT_TRUE(covers(in, per_core_addr, per_core_addr + size));
        EXPECT_TRUE(covers(in, lockstep_addr, lockstep_addr + size));

        // Lockstep reserves every core; a per-core buffer only its own grid.
        const auto out = per_core::get_l1_occupied_ranges(mesh_device, coord, out_of_grid);
        EXPECT_TRUE(covers(out, lockstep_addr, lockstep_addr + size));
        EXPECT_FALSE(overlaps_any(baseline_out, per_core_addr, per_core_addr + size));
        EXPECT_FALSE(overlaps_any(out, per_core_addr, per_core_addr + size));
    }

    EXPECT_EQ(per_core::get_l1_occupied_ranges(mesh_device, coord, in_grid), baseline_in);
    EXPECT_EQ(per_core::get_l1_occupied_ranges(mesh_device, coord, out_of_grid), baseline_out);
}

TEST_F(PerCoreAllocationTest, OccupiedRangesIncludePersistentL1) {
    auto& mesh_device = *this->devices_[0];
    const distributed::MeshCoordinate coord(0, 0);
    ASSERT_GE(mesh_device.compute_with_storage_grid_size().x, 2);

    const CoreCoord sender(0, 0);
    const CoreCoord receiver(1, 0);
    auto space = experimental::CreatePrefetcherPipeSpace(
        mesh_device.mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = CoreRangeSet(CoreRange(sender)),
            .receiver_domain = CoreRangeSet(CoreRange(receiver)),
            .ring_size = 1024,
            .max_receivers_per_pipe = 1,
        });
    auto pipe = space.create_pipe(sender, CoreRangeSet(CoreRange(receiver)));

    for (const auto& core : {sender, receiver}) {
        const auto ranges = per_core::get_l1_occupied_ranges(mesh_device, coord, core);
        EXPECT_TRUE(covers(ranges, pipe.buffer_address(), pipe.buffer_address() + pipe.ring_size())) << core.str();
        EXPECT_TRUE(covers(ranges, pipe.config_address(), pipe.config_address() + pipe.config_page_size()))
            << core.str();
    }
}

TEST_F(PerCoreAllocationTest, OccupiedRangesIncludePersistentL1AcrossSubmeshes) {
    auto parent = this->devices_[0];
    auto submesh = parent->create_submesh(distributed::MeshShape(1, 1));
    const distributed::MeshCoordinate coord(0, 0);
    ASSERT_GE(parent->compute_with_storage_grid_size().x, 2);

    const CoreCoord sender(0, 0);
    const CoreCoord receiver(1, 0);
    // A pipe reserves persistent L1 on the mesh it is created on; the other mesh must still see it.
    for (const auto& [owner, viewer] : {std::pair{parent, submesh}, std::pair{submesh, parent}}) {
        auto space = experimental::CreatePrefetcherPipeSpace(
            owner->mesh_command_queue(0),
            experimental::PrefetcherPipeSpaceConfig{
                .sender_cores = CoreRangeSet(CoreRange(sender)),
                .receiver_domain = CoreRangeSet(CoreRange(receiver)),
                .ring_size = 1024,
                .max_receivers_per_pipe = 1,
            });
        auto pipe = space.create_pipe(sender, CoreRangeSet(CoreRange(receiver)));
        const auto ranges = per_core::get_l1_occupied_ranges(*viewer, coord, sender);
        EXPECT_TRUE(covers(ranges, pipe.buffer_address(), pipe.buffer_address() + pipe.ring_size()));
        EXPECT_TRUE(covers(ranges, pipe.config_address(), pipe.config_address() + pipe.config_page_size()));
    }
}

TEST_F(PerCoreAllocationTest, OccupiedRangesWholeDeviceMatchesPerCore) {
    auto& mesh_device = *this->devices_[0];
    auto* device = mesh_device.get_devices()[0];
    const distributed::MeshCoordinate coord(0, 0);

    CoreRange core_range(CoreCoord(0, 0), CoreCoord(1, 0));
    ShardSpecBuffer shard_spec(CoreRangeSet(core_range), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1});
    auto per_core_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    per_core::set_per_core_allocation(per_core_args, true);
    auto per_core_buf = BufferImpl::create(device, 2 * PAGE_SIZE, PAGE_SIZE, BufferType::L1, per_core_args);

    const auto by_core = per_core::get_l1_occupied_ranges(mesh_device, coord);
    EXPECT_EQ(by_core.size(), device->allocator()->get_num_banks(BufferType::L1));
    for (const auto& [core, ranges] : by_core) {
        EXPECT_EQ(ranges, per_core::get_l1_occupied_ranges(mesh_device, coord, core)) << core.str();
    }
}

TEST_F(PerCoreAllocationTest, DeviceBuffersShareMeshBufferUniqueId) {
    auto& mesh_device = *this->devices_[0];
    CoreRange core_range(CoreCoord(0, 0), CoreCoord(1, 0));
    ShardSpecBuffer shard_spec(CoreRangeSet(core_range), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1});
    auto sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    per_core::set_per_core_allocation(sharding_args, true);
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = PAGE_SIZE, .buffer_type = BufferType::L1, .sharding_args = sharding_args};
    const distributed::ReplicatedBufferConfig buffer_config{.size = 2 * PAGE_SIZE};

    // The allocator and graph tracking see the device buffers' IDs, so they must identify the MeshBuffer.
    auto mesh_buffer = distributed::MeshBuffer::create(buffer_config, local_config, &mesh_device);
    ASSERT_TRUE(mesh_buffer->unique_id().has_value());
    for (const auto& coord : mesh_device.get_view().get_local_mesh_coord_range()) {
        EXPECT_EQ(mesh_buffer->get_device_buffer(coord)->unique_id(), *mesh_buffer->unique_id());
    }

    const distributed::MeshCoordinate coord(0, 0);
    auto single_device = per_core::create_on_single_device(buffer_config, local_config, &mesh_device, coord);
    ASSERT_TRUE(single_device->unique_id().has_value());
    EXPECT_NE(*single_device->unique_id(), *mesh_buffer->unique_id());
    EXPECT_EQ(single_device->get_device_buffer(coord)->unique_id(), *single_device->unique_id());
}

// Frees a per-core MeshBuffer of a submesh after the submesh closed, and also after it was destroyed, while its parent
// keeps the devices open. The free must still release the allocation on the devices, so that the parent can allocate
// the same address again.
TEST_F(PerCoreAllocationTest, ClosedSubmeshFreesPerCoreAllocationOnOpenParent) {
    auto parent = this->devices_[0];
    const CoreCoord core(0, 0);
    ShardSpecBuffer shard_spec(CoreRangeSet(CoreRange(core)), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {1, 1});
    auto sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    per_core::set_per_core_allocation(sharding_args, true);
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = PAGE_SIZE, .buffer_type = BufferType::L1, .sharding_args = sharding_args};
    const distributed::ReplicatedBufferConfig buffer_config{.size = PAGE_SIZE};
    const distributed::MeshCoordinate coord(0, 0);

    for (const bool destroy_submesh : {false, true}) {
        SCOPED_TRACE(destroy_submesh ? "submesh destroyed" : "submesh closed");
        auto submesh = parent->create_submesh(distributed::MeshShape(1, 1));
        auto stale = distributed::MeshBuffer::create(buffer_config, local_config, submesh.get());
        const DeviceAddr address = per_core::get_per_core_address(*stale, coord, core);
        submesh->close();
        if (destroy_submesh) {
            submesh.reset();
        }
        stale.reset();

        auto reallocated = distributed::MeshBuffer::create(buffer_config, local_config, parent.get());
        EXPECT_EQ(per_core::get_per_core_address(*reallocated, coord, core), address);
    }
}

// ================== Per-core buffers at one common address ==================

// A per-core global semaphore reserves L1 only on its own cores, at the address it reports, and holds its value
// there. Its copies share the reservation, and the last one to go frees it.
TEST_F(PerCoreAllocationTest, PerCoreGlobalSemaphoreReservesOnlyItsCores) {
    auto md = this->devices_[0];
    const distributed::MeshCoordinate coord(0, 0);
    ASSERT_GE(md->compute_with_storage_grid_size().x, 3);

    const std::vector<CoreCoord> semaphore_cores{CoreCoord(0, 0), CoreCoord(1, 0)};
    const CoreCoord other_core(2, 0);
    const CoreRangeSet cores(CoreRange(CoreCoord(0, 0), CoreCoord(1, 0)));
    const auto baseline_first = per_core::get_l1_occupied_ranges(*md, coord, semaphore_cores[0]);
    const auto baseline_second = per_core::get_l1_occupied_ranges(*md, coord, semaphore_cores[1]);
    const auto baseline_other = per_core::get_l1_occupied_ranges(*md, coord, other_core);
    const auto device_id = internal::get_device(*md, coord)->id();

    {
        const uint32_t initial_value = 7;
        const uint32_t reset_value = 9;
        auto semaphore = per_core::CreatePerCoreGlobalSemaphore(*md, cores, initial_value);
        const DeviceAddr address = semaphore.address();
        const DeviceAddr end = address + sizeof(uint32_t);
        EXPECT_GT(address, 0u) << "0 means the semaphore reported no address";
        EXPECT_LE(end, md->l1_size_per_core());
        EXPECT_EQ(address % MetalContext::instance().hal().get_alignment(HalMemType::L1), 0u);

        for (const auto& core : semaphore_cores) {
            EXPECT_TRUE(covers(per_core::get_l1_occupied_ranges(*md, coord, core), address, end)) << core.str();
        }
        EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, other_core), baseline_other)
            << "the semaphore also occupies L1 on a core it was not created on";

        auto read_value = [&](const CoreCoord& core) {
            return MetalContext::instance()
                .get_cluster()
                .read_core(device_id, md->worker_core_from_logical_core(core), address, sizeof(uint32_t))[0];
        };
        distributed::Synchronize(*md, std::nullopt);
        for (const auto& core : semaphore_cores) {
            EXPECT_EQ(read_value(core), initial_value) << core.str();
        }
        semaphore.reset_semaphore_value(reset_value);
        distributed::Synchronize(*md, std::nullopt);
        for (const auto& core : semaphore_cores) {
            EXPECT_EQ(read_value(core), reset_value) << core.str();
        }

        {
            GlobalSemaphore copy = semaphore;
            EXPECT_EQ(copy.address(), address);
        }
        EXPECT_TRUE(covers(per_core::get_l1_occupied_ranges(*md, coord, semaphore_cores[0]), address, end))
            << "destroying a copy freed the L1 the original still uses";
    }

    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, semaphore_cores[0]), baseline_first);
    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, semaphore_cores[1]), baseline_second);
    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, other_core), baseline_other);
}

// The form scoped to one device behaves the same on the one device of a unit mesh.
TEST_F(PerCoreAllocationTest, PerCoreGlobalSemaphoreOnOneDevice) {
    auto md = this->devices_[0];
    const distributed::MeshCoordinate coord(0, 0);
    ASSERT_GE(md->compute_with_storage_grid_size().x, 2);

    const CoreCoord semaphore_core(0, 0);
    const CoreCoord other_core(1, 0);
    const auto baseline = per_core::get_l1_occupied_ranges(*md, coord, semaphore_core);
    const auto baseline_other = per_core::get_l1_occupied_ranges(*md, coord, other_core);
    const auto device_id = internal::get_device(*md, coord)->id();

    {
        const uint32_t initial_value = 3;
        const uint32_t reset_value = 4;
        auto semaphore =
            per_core::CreatePerCoreGlobalSemaphore(*md, CoreRangeSet(CoreRange(semaphore_core)), initial_value, coord);
        const DeviceAddr address = semaphore.address();
        EXPECT_GT(address, 0u) << "0 means the semaphore reported no address";
        EXPECT_TRUE(covers(
            per_core::get_l1_occupied_ranges(*md, coord, semaphore_core), address, address + sizeof(uint32_t)));
        EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, other_core), baseline_other);

        auto read_value = [&]() {
            return MetalContext::instance()
                .get_cluster()
                .read_core(device_id, md->worker_core_from_logical_core(semaphore_core), address, sizeof(uint32_t))[0];
        };
        distributed::Synchronize(*md, std::nullopt);
        EXPECT_EQ(read_value(), initial_value);
        semaphore.reset_semaphore_value(reset_value);
        distributed::Synchronize(*md, std::nullopt);
        EXPECT_EQ(read_value(), reset_value);
    }

    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, semaphore_core), baseline);
    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, other_core), baseline_other);
}

// Two cores whose highest free L1 address differs still get one address from create_at_common_address, and a
// semaphore over them reports an address that is reserved on both. A plain per-core buffer gets two addresses.
TEST_F(PerCoreAllocationTest, CommonAddressWhenCoresHoldDifferentL1) {
    auto md = this->devices_[0];
    auto* device = md->impl().get_devices()[0];
    const distributed::MeshCoordinate coord(0, 0);
    ASSERT_GE(md->compute_with_storage_grid_size().x, 2);
    const CoreCoord first(0, 0);
    const CoreCoord second(1, 0);

    // Occupy L1 on the first core only.
    ShardSpecBuffer blocker_spec(
        CoreRangeSet(CoreRange(first)), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {1, 1});
    auto blocker_args = BufferShardingArgs(blocker_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    per_core::set_per_core_allocation(blocker_args, true);
    auto blocker = BufferImpl::create(device, PAGE_SIZE, PAGE_SIZE, BufferType::L1, blocker_args);
    const DeviceAddr blocker_addr = per_core::get_per_core_address(*blocker, first);
    const DeviceAddr blocker_end = blocker_addr + blocker->aligned_size_per_bank();
    ASSERT_FALSE(overlaps_any(per_core::get_l1_occupied_ranges(*md, coord, second), blocker_addr, blocker_end));
    const auto baseline_first = per_core::get_l1_occupied_ranges(*md, coord, first);
    const auto baseline_second = per_core::get_l1_occupied_ranges(*md, coord, second);

    CoreRange core_range(first, second);
    ShardSpecBuffer shard_spec(CoreRangeSet(core_range), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {2, 1});
    auto sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    per_core::set_per_core_allocation(sharding_args, true);
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = PAGE_SIZE, .buffer_type = BufferType::L1, .sharding_args = sharding_args};
    const distributed::ReplicatedBufferConfig buffer_config{.size = 2 * PAGE_SIZE};

    {
        // The premise of the test: left alone, the two cores place the same buffer at different addresses.
        auto plain = distributed::MeshBuffer::create(buffer_config, local_config, md.get());
        ASSERT_NE(
            per_core::get_per_core_address(*plain, coord, first),
            per_core::get_per_core_address(*plain, coord, second));
    }

    {
        auto common = per_core::create_at_common_address(buffer_config, local_config, md.get());
        const DeviceAddr address = common->address();
        const DeviceAddr end = address + PAGE_SIZE;
        EXPECT_GT(address, 0u);
        EXPECT_EQ(per_core::get_per_core_address(*common, coord, first), address);
        EXPECT_EQ(per_core::get_per_core_address(*common, coord, second), address);
        EXPECT_FALSE(address < blocker_end && blocker_addr < end) << "placed over the buffer already on the first core";
        EXPECT_TRUE(covers(per_core::get_l1_occupied_ranges(*md, coord, first), address, end));
        EXPECT_TRUE(covers(per_core::get_l1_occupied_ranges(*md, coord, second), address, end));

        // The form scoped to one device gives the same kind of buffer.
        auto on_one_device = per_core::create_at_common_address(buffer_config, local_config, md.get(), coord);
        const DeviceAddr one_device_address = on_one_device->address();
        EXPECT_NE(one_device_address, address);
        EXPECT_EQ(per_core::get_per_core_address(*on_one_device, coord, first), one_device_address);
        EXPECT_EQ(per_core::get_per_core_address(*on_one_device, coord, second), one_device_address);
    }
    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, first), baseline_first);
    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, second), baseline_second);

    {
        auto semaphore =
            per_core::CreatePerCoreGlobalSemaphore(*md, CoreRangeSet(core_range), /*initial_value=*/uint32_t{0});
        const DeviceAddr address = semaphore.address();
        const DeviceAddr end = address + sizeof(uint32_t);
        EXPECT_FALSE(address < blocker_end && blocker_addr < end) << "placed over the buffer already on the first core";
        EXPECT_TRUE(covers(per_core::get_l1_occupied_ranges(*md, coord, first), address, end));
        EXPECT_TRUE(covers(per_core::get_l1_occupied_ranges(*md, coord, second), address, end));
    }
    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, first), baseline_first);
    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, second), baseline_second);

    // Only a per-core L1 buffer can be asked for.
    const distributed::DeviceLocalBufferConfig lockstep_config{
        .page_size = PAGE_SIZE,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED)};
    EXPECT_ANY_THROW(per_core::create_at_common_address(buffer_config, lockstep_config, md.get()));
    EXPECT_EQ(per_core::get_l1_occupied_ranges(*md, coord, first), baseline_first);
}

using OccupiedRangesLockstepModeTest = MeshDeviceSingleCardBufferFixture;

TEST_F(OccupiedRangesLockstepModeTest, OccupiedRangesRequireHybrid) {
    auto& mesh_device = *this->devices_[0];
    if (mesh_device.allocator_impl()->get_config().allocator_mode == AllocatorMode::HYBRID) {
        GTEST_SKIP() << "Device opened in HYBRID mode";
    }
    const distributed::MeshCoordinate coord(0, 0);
    EXPECT_ANY_THROW(per_core::get_l1_occupied_ranges(mesh_device, coord, CoreCoord(0, 0)));
    EXPECT_ANY_THROW(per_core::get_l1_occupied_ranges(mesh_device, coord));
}

}  // namespace tt::tt_metal
