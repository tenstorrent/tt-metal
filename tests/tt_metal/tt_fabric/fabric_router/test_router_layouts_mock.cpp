// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Router channel layouts on a mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH); skipped without one.

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/dispatch/dispatch_core_common.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/builder/router_runtime_args.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_fabric {
namespace {

using tt::tt_metal::MetalContext;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshDeviceConfig;
using tt::tt_metal::distributed::SystemMesh;

// Skips unless a mock cluster is configured; resets the fabric config and the VC2 and host RDMA flags afterwards so
// tests don't leak state into each other.
class RouterLayoutMockTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") == nullptr) {
            GTEST_SKIP() << "needs a mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH)";
        }
    }
    void TearDown() override {
        if (IsSkipped()) {
            return;
        }
        SetFabricConfig(FabricConfig::DISABLED);
        MetalContext::instance().rtoptions().set_enable_fabric_vc2(false);
        MetalContext::instance().rtoptions().set_enable_fabric_host_rdma(false);
    }
};

// A router with fewer senders than the fabric maxima (no Z sender, say) still has its VC2 sender's connection
// semaphore and producer cursor (runtime args) at its own VC2 index, after its own VC0 and VC1 senders.
TEST_F(RouterLayoutMockTest, Vc2BookkeepingAtRouterIndex) {
    // Open the whole mock system as a 2D fabric with VC2 enabled; `config` is the fabric-wide router config, whose
    // per-VC sender counts are the maxima.
    MetalContext::instance().rtoptions().set_enable_fabric_vc2(true);
    SetFabricConfig(FabricConfig::FABRIC_2D);
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = MetalContext::instance().get_control_plane();
    const auto& fabric_context = control_plane.get_fabric_context();
    const auto& config = fabric_context.get_builder_context().get_fabric_router_config();
    if (config.num_used_sender_channels_per_vc[2] == 0) {
        mesh->close();
        GTEST_SKIP() << "VC2 not active on this cluster";
    }

    // Pick one active router: the first fabric ethernet channel of the first device.
    auto* device = mesh->impl().get_devices().front();
    const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(device->id());
    const auto [chan, direction] = *control_plane.get_active_fabric_eth_channels(node).begin();
    const auto eth_core = MetalContext::instance().get_cluster().get_soc_desc(device->id()).get_eth_core_for_channel(
        chan, CoordSystem::LOGICAL);
    // This router's own sender counts per VC: one VC0 sender fewer than the maximum (no Z sender, say). Its VC2 sender
    // therefore sits at index VC0 count + VC1 count, not at the fabric-wide VC2 index.
    std::array<size_t, builder_config::MAX_NUM_VCS> counts = {
        config.num_used_sender_channels_per_vc[0] - 1,
        config.num_used_sender_channels_per_vc[1],
        config.num_used_sender_channels_per_vc[2]};
    const size_t vc2 = counts[0] + counts[1];

    // Build the router with the trimmed counts, in both worker connection modes, and read back its runtime arg values.
    for (const bool worker_connection_mode : {false, true}) {
        tt::tt_metal::Program program;
        const auto builder = FabricEriscDatamoverBuilder::build(
            fabric_context,
            tt::tt_metal::get_core_type_from_config(MetalContext::instance().get_dispatch_core_config()),
            device,
            program,
            eth_core,
            node,
            control_plane.get_connected_mesh_chip_chan_ids(node, chan).first,
            config,
            std::vector<bool>(config.num_used_sender_channels, false),
            fabric_context.router_needs_deadlock_avoidance(
                control_plane, node, direction, EdgeCapability::INTRAMESH_CARDINAL),
            worker_connection_mode,
            direction,
            false,
            counts);
        // Pack ERISC 0's runtime args (the sender role's), then read them back with the walk the router reads them
        // with: the VC2 sender's values must come back at its index, and every word must survive the round trip.
        const RouterShape shape = builder.get_router_shape();
        const RouterRoles roles = builder.get_router_roles(0);
        ASSERT_TRUE(roles.sender);
        const std::vector<uint32_t> rt_args = builder.get_runtime_args(0);
        const RouterRuntimeArgValues read_back = unpack_router_runtime_args(rt_args, shape, roles);
        EXPECT_EQ(read_back.connection_semaphores.at(vc2), config.sender_channels_connection_semaphore_address[vc2])
            << "worker_connection_mode=" << worker_connection_mode;
        EXPECT_EQ(read_back.producer_cursors.at(vc2), config.sender_channels_buffer_index_semaphore_address[vc2])
            << "worker_connection_mode=" << worker_connection_mode;
        EXPECT_EQ(pack_router_runtime_args(read_back, shape, roles), rt_args)
            << "worker_connection_mode=" << worker_connection_mode;
    }
    mesh->close();
}

// The router zeroes every serviced sender channel's producer cursor at launch and, on an inter-domain router, each
// worker channel's after a reconnect, so each channel's cursor runtime arg must be its own buffer-index word (with 0
// the router zeroes L1 address 0 instead, and a host_rdma producer that reconnects resumes at a stale slot). With host
// RDMA on, the host_rdma channel is a worker channel, and the router's published layout names it for the control plane.
TEST_F(RouterLayoutMockTest, HostRdmaChannelIsAWorkerChannel) {
    if (MetalContext::instance().hal().get_arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "host RDMA is Blackhole only";
    }
    MetalContext::instance().rtoptions().set_enable_fabric_host_rdma(true);
    SetFabricConfig(FabricConfig::FABRIC_2D);
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = MetalContext::instance().get_control_plane();
    const auto& fabric_context = control_plane.get_fabric_context();
    const auto& config = fabric_context.get_builder_context().get_fabric_router_config();

    auto* device = mesh->impl().get_devices().front();
    const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(device->id());
    const auto [chan, direction] = *control_plane.get_active_fabric_eth_channels(node).begin();
    // stock shape: the host_rdma channel follows the other VC0 senders
    const auto& layout = fabric_context.get_builder_context().get_router_channel_layout(node, chan);
    EXPECT_EQ(layout.host_rdma_sender, layout.senders[0].size() - 1);

    const std::array<size_t, builder_config::MAX_NUM_VCS> counts = {
        config.num_used_sender_channels_per_vc[0],
        config.num_used_sender_channels_per_vc[1],
        config.num_used_sender_channels_per_vc[2]};
    const uint32_t host_rdma = counts[0] - 1;
    tt::tt_metal::Program program;
    const auto builder = FabricEriscDatamoverBuilder::build(
        fabric_context,
        tt::tt_metal::get_core_type_from_config(MetalContext::instance().get_dispatch_core_config()),
        device,
        program,
        MetalContext::instance()
            .get_cluster()
            .get_soc_desc(device->id())
            .get_eth_core_for_channel(chan, CoordSystem::LOGICAL),
        node,
        control_plane.get_connected_mesh_chip_chan_ids(node, chan).first,
        config,
        std::vector<bool>(config.num_used_sender_channels, false),
        fabric_context.router_needs_deadlock_avoidance(
            control_plane, node, direction, EdgeCapability::INTRAMESH_CARDINAL),
        /*build_in_worker_connection_mode=*/false,
        direction,
        false,
        counts,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        nullptr,
        host_rdma);
    // Read the sender role's runtime args back with the walk the router reads them with.
    const RouterRuntimeArgValues read_back = unpack_router_runtime_args(
        builder.get_runtime_args(0), builder.get_router_shape(), builder.get_router_roles(0));
    for (size_t ch = 0; ch < counts[0] + counts[1] + counts[2]; ++ch) {
        EXPECT_EQ(read_back.producer_cursors.at(ch), config.sender_channels_buffer_index_semaphore_address[ch])
            << "sender channel " << ch;
    }
    EXPECT_EQ(builder.get_compile_time_args(0).at(fmt::format("SENDER_CH_{}_IS_WORKER_CHANNEL", host_rdma)), 1u);
    mesh->close();
}

// A process whose fabric a fabric manager launched still has every local router's layout.
TEST_F(RouterLayoutMockTest, ManagedClientHasRouterLayouts) {
    // Fabric manager mode: the fabric is launched by a manager, but this process must still build every local
    // router's channel layout.
    SetFabricConfig(
        FabricConfig::FABRIC_2D,
        FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        std::nullopt,
        FabricTensixConfig::DISABLED,
        FabricUDMMode::DISABLED,
        FabricManagerMode::ENABLED);
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = MetalContext::instance().get_control_plane();
    const auto& builder_context = control_plane.get_fabric_context().get_builder_context();
    // Every active router (device, ethernet channel) must have a layout; `routers` guards against checking none.
    size_t routers = 0;
    for (const auto id : mesh->get_device_ids()) {
        const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(id);
        for (const auto& [chan, direction] : control_plane.get_active_fabric_eth_channels(node)) {
            ++routers;
            EXPECT_NE(builder_context.find_router_channel_layout(node, chan), nullptr)
                << "router " << node << " channel " << static_cast<int>(chan);
        }
    }
    mesh->close();
    EXPECT_GT(routers, 0u);
}

// The connection info a worker gets for a router's sender channel 0 (buffer address, slot count, free-slots stream)
// matches that router's channel layout.
TEST_F(RouterLayoutMockTest, RouterConnectionInfoMatchesLayout) {
    SetFabricConfig(FabricConfig::FABRIC_2D);
    auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
    const auto& control_plane = MetalContext::instance().get_control_plane();
    const auto& builder_context = control_plane.get_fabric_context().get_builder_context();
    size_t routers = 0;
    for (const auto id : mesh->get_device_ids()) {
        const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(id);
        for (const auto& [chan, direction] : control_plane.get_active_fabric_eth_channels(node)) {
            ++routers;
            // Connection info for sender channel 0 vs the layout's VC0 sender 0.
            const auto info = control_plane.get_router_connection_info(node, chan, 0);
            const auto& ch0 = builder_context.get_router_channel_layout(node, chan).senders[0].at(0);
            EXPECT_EQ(info.edm_buffer_base_addr, ch0.base_address);
            EXPECT_EQ(info.num_buffers_per_channel, ch0.num_slots);
            EXPECT_EQ(info.worker_free_slots_stream_id, connection_interface::sender_channel_0_free_slots_stream_id);
        }
    }
    mesh->close();
    EXPECT_GT(routers, 0u);
}

// Only some of the chips opened (a 1x4 on a 2x4 box, say): the routers facing unopened chips build against their own
// receivers, as stock does.
TEST_F(RouterLayoutMockTest, SubsetOfChipsBuilds) {
    const auto shape = SystemMesh::instance().shape();
    if (shape.mesh_size() < 2) {
        GTEST_SKIP() << "needs at least 2 chips";
    }
    const auto subset = shape[0] > 1 ? tt::tt_metal::distributed::MeshShape(1, shape[1])
                                     : tt::tt_metal::distributed::MeshShape(1, shape[1] / 2);
    SetFabricConfig(FabricConfig::FABRIC_1D);
    auto mesh = MeshDevice::create(MeshDeviceConfig(subset));
    EXPECT_EQ(mesh->num_devices(), subset.mesh_size());
    mesh->close();
}

}  // namespace
}  // namespace tt::tt_fabric
