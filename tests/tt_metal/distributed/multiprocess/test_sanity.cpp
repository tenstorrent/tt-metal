// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <impl/context/metal_context.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/memory/buffer/distributed_host_buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/mesh_device_ownership.hpp>
#include <tt_stl/cleanup.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/distributed/dummy_mesh_command_queue.hpp"

#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"

namespace tt::tt_metal::distributed {

using ::testing::ElementsAre;
using ::tt::tt_fabric::MeshHostRankId;
using ::tt::tt_fabric::MeshId;

// Parameterized test fixture for mesh device validation
class BigMeshDualRankMeshShapeSweepFixture : public MeshDeviceFixtureBase,
                                             public testing::WithParamInterface<MeshShape> {
public:
    BigMeshDualRankMeshShapeSweepFixture() :
        MeshDeviceFixtureBase(Config{
            .mesh_shape = GetParam(),
        }) {}
};

INSTANTIATE_TEST_SUITE_P(
    BigMeshDualRankMeshShapeSweep,
    BigMeshDualRankMeshShapeSweepFixture,
    ::testing::Values(
        MeshShape(2, 4),
        MeshShape(1, 1),
        MeshShape(1, 2),
        MeshShape(2, 1),
        MeshShape(2, 2),
        MeshShape(1, 8),
        MeshShape(8, 1)));

using BigMeshDualRankTest2x4 = MeshDevice2x4Fixture;

TEST(BigMeshDualRankTest, DistributedContext) {
    const auto& dctx = MetalContext::instance().global_distributed_context();
    EXPECT_EQ(dctx.size(), multihost::Size(2));
}

TEST(BigMeshDualRankTest, LocalRankBinding) {
    const auto& global_context = MetalContext::instance().global_distributed_context();
    auto& control_plane = MetalContext::instance().get_control_plane();

    tt_fabric::MeshHostRankId local_rank_binding = control_plane.get_local_host_rank_id_binding();
    if (global_context.rank() == multihost::Rank(0)) {
        EXPECT_EQ(local_rank_binding, MeshHostRankId(0));
    } else {
        EXPECT_EQ(local_rank_binding, MeshHostRankId(1));
    }

    const auto local_mesh_ids = control_plane.get_local_mesh_id_bindings();
    ASSERT_THAT(local_mesh_ids, ElementsAre(MeshId(0)));

    if (*global_context.rank() == 0) {
        EXPECT_EQ(control_plane.get_local_mesh_offset(), MeshCoordinate(0, 0));
    } else {
        EXPECT_EQ(control_plane.get_local_mesh_offset(), MeshCoordinate(0, 2));
    }

    const auto mesh_subcontext = control_plane.get_distributed_context(MeshId(0));
    ASSERT_NE(mesh_subcontext, nullptr);
    EXPECT_EQ(mesh_subcontext->size(), multihost::Size(2));

    std::array original_ranks = {0, 1};
    std::array translated_ranks = {-1, -1};
    mesh_subcontext->translate_ranks_to_other_ctx(
        original_ranks,
        tt::tt_metal::distributed::multihost::DistributedContext::get_current_world(),
        translated_ranks);

    EXPECT_THAT(translated_ranks, ElementsAre(0, 1));
    EXPECT_NE(MetalContext::instance().global_distributed_context().id(), mesh_subcontext->id());

    const auto local_subcontext = control_plane.get_host_local_context();
    ASSERT_NE(local_subcontext, nullptr);
    EXPECT_EQ(local_subcontext->rank(), multihost::Rank(0));
    EXPECT_EQ(local_subcontext->size(), multihost::Size(1));
    EXPECT_NE(MetalContext::instance().global_distributed_context().id(), local_subcontext->id());
}

TEST_P(BigMeshDualRankMeshShapeSweepFixture, MeshDeviceValidation) { EXPECT_EQ(mesh_device_->shape(), GetParam()); }

TEST_F(BigMeshDualRankTest2x4, SystemMeshValidation) {
    ASSERT_NO_THROW({ MetalContext::instance().get_system_mesh(); });

    const auto& system_mesh = MetalContext::instance().get_system_mesh();
    EXPECT_EQ(system_mesh.local_shape(), MeshShape(2, 2));

    auto mapped_devices = system_mesh.get_mapped_devices(MeshShape(2, 4));
    const MeshContainer<MaybeRemote<int>> physical_device_ids(MeshShape(2, 4), std::move(mapped_devices.device_ids));
    const MeshContainer<tt::tt_fabric::FabricNodeId> fabric_node_ids(
        MeshShape(2, 4), std::move(mapped_devices.fabric_node_ids));

    // Generic local/remote validation
    int local_count = 0;
    int remote_count = 0;
    int col_counts[4] = {0, 0, 0, 0};

    for (uint32_t row = 0; row < 2; ++row) {
        for (uint32_t col = 0; col < 4; ++col) {
            MeshCoordinate coord(row, col);
            const auto& dev = physical_device_ids.at(coord);
            if (dev.is_local()) {
                local_count++;
                col_counts[col]++;
            } else if (dev.is_remote()) {
                remote_count++;
            } else {
                FAIL() << "Device at " << coord << " is neither local nor remote";
            }
        }
    }

    EXPECT_EQ(local_count, 4);
    EXPECT_EQ(remote_count, 4);

    EXPECT_THAT(col_counts, ::testing::AnyOf(ElementsAre(2, 2, 0, 0), ElementsAre(0, 0, 2, 2)));

    // Check fabric node IDs are set for all devices, globally.
    EXPECT_EQ(fabric_node_ids.at(MeshCoordinate(0, 0)).chip_id, 0);
    EXPECT_EQ(fabric_node_ids.at(MeshCoordinate(0, 1)).chip_id, 1);
    EXPECT_EQ(fabric_node_ids.at(MeshCoordinate(0, 2)).chip_id, 2);
    EXPECT_EQ(fabric_node_ids.at(MeshCoordinate(0, 3)).chip_id, 3);
    EXPECT_EQ(fabric_node_ids.at(MeshCoordinate(1, 0)).chip_id, 4);
    EXPECT_EQ(fabric_node_ids.at(MeshCoordinate(1, 1)).chip_id, 5);
    EXPECT_EQ(fabric_node_ids.at(MeshCoordinate(1, 2)).chip_id, 6);
    EXPECT_EQ(fabric_node_ids.at(MeshCoordinate(1, 3)).chip_id, 7);
}

TEST_F(BigMeshDualRankTest2x4, DistributedHostBuffer) {
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();

    DistributedHostBuffer host_buffer = DistributedHostBuffer::create(mesh_device_->get_view());
    auto rank = control_plane.get_local_host_rank_id_binding();

    for (const auto& coord : ::tt::tt_metal::distributed::MeshCoordinateRange(mesh_device_->get_view().shape())) {
        host_buffer.emplace_shard(coord, [rank]() { return HostBuffer(std::vector<int>(3, *rank)); });
    }

    auto validate_local_shards = [rank](const HostBuffer& buffer) {
        fmt::print(
            "Rank {}: {}\n", *rank, std::vector<int>(buffer.view_as<int>().begin(), buffer.view_as<int>().end()));
        auto span = buffer.view_as<int>();
        for (const auto& value : span) {
            EXPECT_EQ(value, *rank);
        }
    };

    host_buffer.apply(validate_local_shards);
}

TEST_F(BigMeshDualRankTest2x4, SimpleShardedBufferTest) {
    // Simple test with a 2x4 mesh, 64x128 buffer, 32x32 shards
    uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);
    DeviceLocalBufferConfig per_device_buffer_config{
        .page_size = single_tile_size, .buffer_type = BufferType::DRAM, .bottom_up = true};

    Shape2D global_buffer_shape = {64, 128};
    Shape2D shard_shape = {32, 32};

    uint32_t global_buffer_size = global_buffer_shape.height() * global_buffer_shape.width() * sizeof(uint32_t);

    ShardedBufferConfig sharded_config{
        .global_size = global_buffer_size,
        .global_buffer_shape = global_buffer_shape,
        .shard_shape = shard_shape,
        .shard_orientation = ShardOrientation::ROW_MAJOR,
    };

    auto mesh_buffer = MeshBuffer::create(sharded_config, per_device_buffer_config, mesh_device_.get());

    // Create input data
    std::vector<uint32_t> src_vec(global_buffer_shape.height() * global_buffer_shape.width(), 0);
    std::iota(src_vec.begin(), src_vec.end(), 0);

    // Write and read back
    EnqueueWriteMeshBuffer(mesh_device_->mesh_command_queue(0), mesh_buffer, src_vec);
    std::vector<uint32_t> dst_vec;
    EnqueueReadMeshBuffer(mesh_device_->mesh_command_queue(0), dst_vec, mesh_buffer);

    // The expectation is that EnqueueWriteMeshBuffer/EnqueueReadMeshBuffer
    // should handle sharding/unsharding transparently, so dst should equal src
    for (int i = 0; i < dst_vec.size(); i++) {
        auto shard_row = i / global_buffer_shape.width();
        auto shard_col = i % global_buffer_shape.width();
        auto device_row = shard_row / shard_shape.height();
        auto device_col = shard_col / shard_shape.width();
        if (mesh_device_->impl().is_local(MeshCoordinate(device_row, device_col))) {
            EXPECT_EQ(dst_vec[i], src_vec[i]) << "Mismatch at index: " << i;
        }
    }
}

TEST_F(BigMeshDualRankTest2x4, WorkerCoreFromLogicalCoreRejectsCoordinatesOwnedByAnotherRank) {
    const CoreCoord logical_core{0, 0};
    int remote_coordinates = 0;

    for (const auto& mesh_coordinate : MeshCoordinateRange(mesh_device_->shape())) {
        if (mesh_device_->impl().is_local(mesh_coordinate)) {
            EXPECT_EQ(
                tt::tt_metal::experimental::Device::worker_core_from_logical_core(
                    *mesh_device_, mesh_coordinate, logical_core),
                mesh_device_->impl().get_device(mesh_coordinate)->worker_core_from_logical_core(logical_core));
        } else {
            ++remote_coordinates;
            EXPECT_ANY_THROW(tt::tt_metal::experimental::Device::worker_core_from_logical_core(
                *mesh_device_, mesh_coordinate, logical_core));
        }
    }

    // The rejection is the point of this test: a binding that gives one rank the whole mesh would
    // pass every assertion above without exercising it.
    EXPECT_GT(remote_coordinates, 0);
}

// Each rank answers for every chip without communicating. At every coordinate the answer must be the rank that drives
// that chip, which the ranks learn here by pooling their local chips.
TEST_F(BigMeshDualRankTest2x4, OwnerRankOfEveryCoordinate) {
    // A copy, not a reference: set_current_world() below replaces the global a reference would follow.
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    const multihost::ContextPtr world = multihost::DistributedContext::get_current_world();
    struct Case {
        std::shared_ptr<MeshDevice> mesh;
        size_t num_owners;
    };
    const std::vector<Case> cases = {
        {mesh_device_, 2},
        // Off the origin and across both ranks' chips: coordinates are the submesh's own.
        {mesh_device_->create_submesh(MeshShape(2, 2), MeshCoordinate(0, 1)), 2},
        // One rank's chips only: the other rank drives none of this mesh and still gets an answer.
        {mesh_device_->create_submesh(MeshShape(2, 2), MeshCoordinate(0, 0)), 1},
    };
    // Every collective runs before any query, so a rank whose query throws cannot leave the other in one.
    std::vector<std::vector<int>> owner_by_case;
    for (const auto& c : cases) {
        std::vector<int> local_owner;
        for (const auto& coord : MeshCoordinateRange(c.mesh->shape())) {
            local_owner.push_back(c.mesh->impl().is_local(coord) ? *world->rank() : -1);
        }
        auto& owner = owner_by_case.emplace_back(local_owner.size());
        world->all_reduce(ttsl::Span<int>(local_owner), ttsl::Span<int>(owner), multihost::ReduceOp::MAX);
    }
    // A one-rank world for the check at the end; split() is collective, so it is made here.
    const multihost::ContextPtr solo = world->split(multihost::Color{*world->rank()}, multihost::Key{0});

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& [mesh, num_owners] = cases[i];
        const auto& owner = owner_by_case[i];
        std::vector<int> answers;
        for (const auto& coord : MeshCoordinateRange(mesh->shape())) {
            answers.push_back(*experimental::get_owner_rank(*mesh, coord));
        }
        EXPECT_EQ(answers, owner) << mesh->shape();

        // The owners pooled must cover the case: a binding that gave one rank everything would pass the line above.
        const std::set<int> owners(owner.begin(), owner.end());
        EXPECT_EQ(owners.size(), num_owners) << mesh->shape();
        EXPECT_FALSE(owners.contains(-1)) << mesh->shape();

        // coowner_ranks() shares the per-chip lookup; it lists the owners only when there are several.
        const auto expected_coowners =
            num_owners > 1 ? std::vector<int>(owners.begin(), owners.end()) : std::vector<int>{};
        EXPECT_EQ(mesh->impl().coowner_ranks(), expected_coowners) << mesh->shape();
    }

    // The answer is relative to the mesh's communicator, so a one-rank current world installed while the mesh is open
    // must not change it, for a chip of the other rank in particular.
    std::optional<MeshCoordinate> remote_coord;
    int remote_owner = -1;
    size_t index = 0;
    for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
        const int owner = owner_by_case[0][index++];
        if (owner != *world->rank()) {
            remote_coord = coord;
            remote_owner = owner;
            break;
        }
    }
    ASSERT_TRUE(remote_coord.has_value());
    multihost::DistributedContext::set_current_world(solo);
    const auto restore_world = ttsl::make_cleanup([&] { multihost::DistributedContext::set_current_world(world); });
    EXPECT_EQ(*experimental::get_owner_rank(*mesh_device_, *remote_coord), remote_owner) << *remote_coord;
}

TEST_F(BigMeshDualRankTest2x4, SubmeshCreationSingleSubmesh) {
    auto submesh = mesh_device_->create_submesh(MeshShape(2, 2));
    ASSERT_NE(submesh, nullptr);
    EXPECT_EQ(submesh->shape(), MeshShape(2, 2));

    // Make sure the inactive rank returns a DummyMeshCommandQueue
    if (submesh->get_device_ids().empty()) {
        auto& cq = submesh->mesh_command_queue(0);
        EXPECT_TRUE(dynamic_cast<DummyMeshCommandQueue*>(&cq) != nullptr);
    }
}

TEST_F(BigMeshDualRankTest2x4, SubmeshCreationMultipleSubmeshes) {
    auto submeshes = mesh_device_->create_submeshes(MeshShape(2, 2));
    EXPECT_EQ(submeshes.size(), 2);
    for (const auto& submesh : submeshes) {
        ASSERT_NE(submesh, nullptr);
        EXPECT_EQ(submesh->shape(), MeshShape(2, 2));
    }
}

// Each rank owns one 2x2 half of the mesh, so the other half is a submesh with no local devices. A MeshBuffer there has
// no local device buffer, yet its alignment and page queries must agree with the same buffer on this rank's half.
TEST_F(BigMeshDualRankTest2x4, MeshBufferPageQueriesOnRemoteOnlySubmesh) {
    std::shared_ptr<MeshDevice> local_submesh;
    std::shared_ptr<MeshDevice> remote_submesh;
    for (const auto& submesh : mesh_device_->create_submeshes(MeshShape(2, 2))) {
        (submesh->get_device_ids().empty() ? remote_submesh : local_submesh) = submesh;
    }
    ASSERT_NE(local_submesh, nullptr) << "this rank should own one of the 2x2 submeshes";
    ASSERT_NE(remote_submesh, nullptr) << "the other rank should own one of the 2x2 submeshes";

    constexpr DeviceAddr page_size = 100;
    constexpr uint32_t num_pages = 5;
    // 3 shards of 2 pages over 2 nodes: one node holds 2 shards.
    const BufferDistributionSpec distribution_spec(
        Shape({num_pages, 1}), Shape({2, 1}), std::vector<NodeCoord>{NodeCoord(0, 0), NodeCoord(0, 1)});
    const std::vector<std::pair<BufferType, BufferShardingArgs>> configs{
        {BufferType::DRAM, BufferShardingArgs()},
        {BufferType::L1, BufferShardingArgs()},
        {BufferType::L1, BufferShardingArgs(distribution_spec)},
    };
    const ReplicatedBufferConfig buffer_config{.size = num_pages * page_size};
    for (const auto& [buffer_type, sharding_args] : configs) {
        const DeviceLocalBufferConfig device_local_config{
            .page_size = page_size, .buffer_type = buffer_type, .sharding_args = sharding_args};
        auto local_buffer = MeshBuffer::create(buffer_config, device_local_config, local_submesh.get());
        auto remote_buffer = MeshBuffer::create(buffer_config, device_local_config, remote_submesh.get());
        EXPECT_EQ(remote_buffer->device_local_size(), local_buffer->device_local_size());
        EXPECT_EQ(remote_buffer->alignment(), local_buffer->alignment());
        EXPECT_EQ(remote_buffer->aligned_page_size(), local_buffer->aligned_page_size());
        EXPECT_EQ(remote_buffer->num_dev_pages(), local_buffer->num_dev_pages());
        EXPECT_EQ(remote_buffer->aligned_size(), local_buffer->aligned_size());
        // The bank count comes from a local allocator.
        EXPECT_ANY_THROW((void)remote_buffer->aligned_size_per_bank());
    }
}

// Host sockets in caller-reserved L1 on a mesh two ranks share: every rank constructs each socket, only the rank owning
// its chip sets up the host side, and the other keeps the addresses and refuses host I/O.
TEST_F(BigMeshDualRankTest2x4, HostSocketsInCallerL1OnEveryRank) {
    // Host sockets pin host memory to their chip's own PCIe link, which a T3000's Ethernet-connected chips lack. Only
    // the owning rank can tell, and every H2D construction below is collective, so the ranks first agree on the chips.
    const auto& context = mesh_device_->impl().coowner_context();
    ASSERT_NE(context, nullptr) << "both ranks must share the mesh";
    const auto& cluster = MetalContext::instance().get_cluster();
    const bool can_pin = experimental::GetMemoryPinningParameters(*mesh_device_).can_map_to_noc;
    std::vector<MeshCoordinate> coords;
    std::vector<uint32_t> owned_pcie_chip;
    for (const auto& coord : MeshCoordinateRange(mesh_device_->shape())) {
        bool pcie_chip = false;
        if (can_pin && mesh_device_->impl().is_local(coord)) {
            const auto chip = mesh_device_->impl().get_device(coord)->id();
            pcie_chip = cluster.get_associated_mmio_device(chip) == chip;
        }
        coords.push_back(coord);
        owned_pcie_chip.push_back(pcie_chip ? 1 : 0);
    }
    std::vector<uint32_t> pcie_chip(owned_pcie_chip.size());
    context->all_reduce(
        ttsl::Span<uint32_t>(owned_pcie_chip), ttsl::Span<uint32_t>(pcie_chip), multihost::ReduceOp::MAX);
    std::vector<MeshCoordinate> endpoint_coords;
    for (size_t i = 0; i < coords.size(); ++i) {
        if (pcie_chip[i] != 0) {
            endpoint_coords.push_back(coords[i]);
        }
    }
    if (endpoint_coords.empty()) {
        GTEST_SKIP() << "No chip of the mesh can pin host memory to its own PCIe link";
    }

    const CoreCoord core{0, 0};
    const uint32_t fifo_size = 1024;
    const uint32_t page_size = 256;
    const uint32_t h2d_offset =
        D2HSocket::required_config_buffer_size(MetalContext::instance().hal().get_alignment(HalMemType::L1));
    const uint32_t size = h2d_offset + H2DSocket::required_l1_size(*mesh_device_, fifo_size, H2DMode::HOST_PUSH);
    std::optional<MeshCoordinate> first_local;
    for (const auto& coord : coords) {
        if (mesh_device_->impl().is_local(coord)) {
            first_local = coord;
            break;
        }
    }
    ASSERT_TRUE(first_local.has_value());
    std::vector<uint32_t> page(page_size / sizeof(uint32_t), 0);

    int remote_endpoints = 0;
    // Lockstep, then per core where the allocator allows it (TT_METAL_ALLOCATOR_MODE_HYBRID=1): a per-core buffer has
    // no mesh-wide address, so a rank that does not drive the endpoint's chip must take a shard on its own chips.
    const bool hybrid = MetalContext::instance().rtoptions().get_allocator_mode_hybrid();
    for (const bool per_core : {false, true}) {
        if (per_core && !hybrid) {
            continue;
        }
        // One one-core buffer on every chip, allocated but never written: the D2H config buffer at offset 0, the H2D
        // socket after it.
        BufferShardingArgs sharding_args(
            ShardSpecBuffer(CoreRangeSet(core), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
        experimental::per_core_allocation::set_per_core_allocation(sharding_args, per_core);
        const DeviceLocalBufferConfig local_config{
            .page_size = size,
            .buffer_type = BufferType::L1,
            .sharding_args = sharding_args,
            .bottom_up = false,
        };
        const auto l1 = MeshBuffer::create(ReplicatedBufferConfig{.size = size}, local_config, mesh_device_.get());

        for (const auto& coord : endpoint_coords) {
            const MeshCoreCoord endpoint{coord, core};
            const bool owner = mesh_device_->impl().is_local(coord);
            remote_endpoints += owner ? 0 : 1;
            const char* mode = per_core ? " per core" : " lockstep";

            // A failed construction is recorded, not thrown: the H2D constructor's shared-mesh check is collective, so
            // a rank leaving the loop early would leave the other waiting in it.
            std::optional<D2HSocket> d2h;
            EXPECT_NO_THROW(d2h.emplace(
                *mesh_device_, endpoint, fifo_size, *l1, /*l1_offset=*/0, D2HSocket::ProcessScope::InProcess))
                << "at " << coord << mode;
            std::optional<H2DSocket> h2d;
            EXPECT_NO_THROW(h2d.emplace(*mesh_device_, endpoint, fifo_size, *l1, h2d_offset, H2DMode::HOST_PUSH))
                << "at " << coord << mode;
            if (!d2h || !h2d) {
                continue;
            }
            // The endpoint chip's shard on its owner, the first local chip's elsewhere.
            const DeviceAddr shard = experimental::per_core_allocation::get_shard_base_address(
                *l1->get_device_buffer(owner ? coord : *first_local), core);
            EXPECT_EQ(d2h->get_config_buffer_address(), shard) << "at " << coord << mode;
            EXPECT_EQ(h2d->get_config_buffer_address(), shard + h2d_offset) << "at " << coord << mode;
            d2h->set_page_size(page_size);
            h2d->set_page_size(page_size);
            if (!owner) {
                EXPECT_ANY_THROW(d2h->pages_available());
                EXPECT_ANY_THROW(h2d->write(page.data(), 1));
            }
        }
    }
    // The non-owning construction is the point of this test, so the chips kept above must include one the peer owns.
    EXPECT_GT(remote_endpoints, 0);
}

TEST(UnitMeshesDualRankTest2x4, UnitMeshesCreation) {
    auto device_ids_set = tt::tt_metal::MetalContext::instance().get_cluster().user_exposed_chip_ids();
    std::vector<int> device_ids(device_ids_set.begin(), device_ids_set.end());
    auto devs = tt::tt_metal::distributed::MeshDevice::create_unit_meshes(device_ids);
    for (auto& [_, dev] : devs) {
        ASSERT_NE(dev, nullptr);
        EXPECT_EQ(dev->shape(), MeshShape(1, 1));
    }
}

}  // namespace tt::tt_metal::distributed
