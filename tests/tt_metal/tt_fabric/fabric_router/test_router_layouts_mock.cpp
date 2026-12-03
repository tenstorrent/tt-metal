// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Router channel layouts on a mock cluster (TT_METAL_MOCK_CLUSTER_DESC_PATH); skipped without one.

#include <gtest/gtest.h>

#include <cstdlib>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/dispatch/dispatch_core_common.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/builder/fabric_static_sized_channels_allocator.hpp"
#include "tt_metal/fabric/builder/router_channel_layouts.hpp"
#include "tt_metal/fabric/builder/router_runtime_args.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"

namespace tt::tt_fabric {
namespace {

using tt::tt_metal::MetalContext;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshDeviceConfig;
using tt::tt_metal::distributed::SystemMesh;

// Skips unless a mock cluster is configured; resets the fabric config and VC2 flag afterwards so tests don't leak
// state into each other.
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
    auto* device = mesh->get_devices().front();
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
            worker_connection_mode,
            direction,
            false,
            counts);
        // Pack the runtime args, then read them back with the walk the router reads them with: the VC2 sender's
        // values must come back at its index, and every word must survive the round trip.
        const RouterShape shape = builder.get_router_shape();
        const std::vector<uint32_t> rt_args = builder.get_runtime_args();
        const RouterRuntimeArgValues read_back = unpack_router_runtime_args(rt_args, shape);
        EXPECT_EQ(read_back.connection_semaphores.at(vc2), config.sender_channels_connection_semaphore_address[vc2])
            << "worker_connection_mode=" << worker_connection_mode;
        EXPECT_EQ(read_back.producer_cursors.at(vc2), config.sender_channels_buffer_index_semaphore_address[vc2])
            << "worker_connection_mode=" << worker_connection_mode;
        EXPECT_EQ(pack_router_runtime_args(read_back, shape), rt_args)
            << "worker_connection_mode=" << worker_connection_mode;
    }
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

// A layout's channels of one kind in the order the router kernel numbers them: VC0's, then VC1's, then VC2's.
std::vector<RouterChannelLayout::Channel> in_kernel_order(
    const std::array<std::vector<RouterChannelLayout::Channel>, builder_config::MAX_NUM_VCS>& channels_by_vc) {
    std::vector<RouterChannelLayout::Channel> channels;
    for (const auto& vc_channels : channels_by_vc) {
        channels.insert(channels.end(), vc_channels.begin(), vc_channels.end());
    }
    return channels;
}

// The router kernel's channel allocation args agree with the router's own layout, the kernel's channel counts and the
// link peer's published receivers: each sender the router has on its own entry in the kernel's compact order, the
// kernel's other sender positions on an empty entry, the receivers after the senders, and the peer's receivers in the
// remote block. Every router on the cluster, as the fabric sizes it and with one VC0 sender fewer (a router trimmed
// below the fabric's counts), in 1D and 2D.
TEST_F(RouterLayoutMockTest, ChannelAllocationArgsMatchLayouts) {
    for (const auto fabric_config : {FabricConfig::FABRIC_1D, FabricConfig::FABRIC_2D}) {
        SetFabricConfig(fabric_config);
        auto mesh = MeshDevice::create(MeshDeviceConfig(SystemMesh::instance().shape()));
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto& fabric_context = control_plane.get_fabric_context();
        const auto& builder_context = fabric_context.get_builder_context();
        const auto& config = builder_context.get_fabric_router_config();
        const auto core_type =
            tt::tt_metal::get_core_type_from_config(MetalContext::instance().get_dispatch_core_config());

        // Two build variants per router: nullopt builds it with the fabric's own sender counts; the second trims one
        // VC0 sender, so the kernel has a sender position the router doesn't service (needs the empty entry).
        std::vector<std::optional<std::array<size_t, builder_config::MAX_NUM_VCS>>> sender_counts = {std::nullopt};
        if (config.num_used_sender_channels_per_vc[0] > 1) {
            sender_counts.push_back(std::array<size_t, builder_config::MAX_NUM_VCS>{
                config.num_used_sender_channels_per_vc[0] - 1,
                config.num_used_sender_channels_per_vc[1],
                config.num_used_sender_channels_per_vc[2]});
        }

        // Every active router on every device, each in every router variant; `routers` guards against checking none.
        size_t routers = 0;
        for (auto* device : mesh->get_devices()) {
            const auto node = control_plane.get_fabric_node_id_from_physical_chip_id(device->id());
            for (const auto& [chan, direction] : control_plane.get_active_fabric_eth_channels(node)) {
                const auto eth_core = MetalContext::instance()
                                          .get_cluster()
                                          .get_soc_desc(device->id())
                                          .get_eth_core_for_channel(chan, CoordSystem::LOGICAL);
                // The router at the other end of this link, whose receivers this router's senders write into.
                const auto [peer_node, peer_chan] = control_plane.get_connected_mesh_chip_chan_ids(node, chan);
                for (const auto& counts : sender_counts) {
                    ++routers;
                    const std::string where = fmt::format(
                        "{} router {} chan {}{}",
                        enchantum::to_string(fabric_config),
                        node,
                        static_cast<int>(chan),
                        counts.has_value() ? " (one VC0 sender fewer)" : "");
                    tt::tt_metal::Program program;
                    const auto builder = FabricEriscDatamoverBuilder::build(
                        fabric_context,
                        core_type,
                        device,
                        program,
                        eth_core,
                        node,
                        peer_node,
                        config,
                        std::vector<bool>(config.num_used_sender_channels, false),
                        false,
                        direction,
                        false,
                        counts);
                    // The router's named compile-time args; arg() reads one, failing the test if it wasn't emitted.
                    const auto args = builder.get_compile_time_args(0);
                    const auto arg = [&](const std::string& name) -> uint32_t {
                        const auto it = args.find(name);
                        EXPECT_NE(it, args.end()) << where << ": " << name << " not emitted";
                        return it == args.end() ? 0xFFFFFFFF : it->second;
                    };

                    // The expected values: the allocator's own layout, flattened to the kernel's channel numbering.
                    // The kernel's NUM_SENDER_CHANNELS counts sender positions, which may exceed the router's own
                    // senders; the receiver counts must match.
                    const auto* allocator =
                        dynamic_cast<const FabricStaticSizedChannelsAllocator*>(builder.config.channel_allocator.get());
                    ASSERT_NE(allocator, nullptr) << where;
                    const RouterChannelLayout layout = allocator->get_layout();
                    const auto senders = in_kernel_order(layout.senders);
                    const auto receivers = in_kernel_order(layout.receivers);
                    const uint32_t kernel_sender_positions = arg("NUM_SENDER_CHANNELS");
                    const uint32_t kernel_receivers = arg("NUM_RECEIVER_CHANNELS");
                    ASSERT_EQ(
                        senders.size(),
                        arg("ACTUAL_VC0_SENDER_CHANNELS") + arg("ACTUAL_VC1_SENDER_CHANNELS") +
                            arg("ACTUAL_VC2_SENDER_CHANNELS"))
                        << where;
                    ASSERT_LE(senders.size(), kernel_sender_positions) << where;
                    ASSERT_EQ(receivers.size(), kernel_receivers) << where;

                    // This router's own block (LOCAL_ALLOC_*): entry(i) reads entry i's base address and slot count.
                    const uint32_t num_entries = arg("LOCAL_ALLOC_NUM_ENTRIES");
                    const auto entry = [&](uint32_t index) {
                        return RouterChannelLayout::Channel{
                            arg(fmt::format("LOCAL_ALLOC_ENTRY_{}_BASE", index)),
                            arg(fmt::format("LOCAL_ALLOC_ENTRY_{}_SLOTS", index))};
                    };
                    // Sender positions: the router's own senders use entries 0..n-1 in kernel order; the extra
                    // positions point at an empty (0 slot) entry.
                    for (size_t c = 0; c < kernel_sender_positions; ++c) {
                        const uint32_t index = arg(fmt::format("SENDER_CH_{}_ALLOC_ENTRY", c));
                        ASSERT_LT(index, num_entries) << where << ": sender " << c;
                        const auto channel = entry(index);
                        if (c < senders.size()) {
                            EXPECT_EQ(index, c) << where << ": sender " << c;
                            EXPECT_EQ(channel.base_address, senders[c].base_address) << where << ": sender " << c;
                            EXPECT_EQ(channel.num_slots, senders[c].num_slots) << where << ": sender " << c;
                        } else {
                            EXPECT_EQ(channel.num_slots, 0u) << where << ": unserviced sender position " << c;
                        }
                    }
                    // ...and no sender names are emitted past the kernel's sender positions.
                    EXPECT_FALSE(args.contains(fmt::format("SENDER_CH_{}_ALLOC_ENTRY", kernel_sender_positions)))
                        << where;
                    // Receivers: their entries come right after the sender entries.
                    for (size_t c = 0; c < kernel_receivers; ++c) {
                        const uint32_t index = arg(fmt::format("RECEIVER_CH_{}_ALLOC_ENTRY", c));
                        ASSERT_LT(index, num_entries) << where << ": receiver " << c;
                        EXPECT_EQ(index, senders.size() + c) << where << ": receiver " << c;
                        const auto channel = entry(index);
                        EXPECT_EQ(channel.base_address, receivers[c].base_address) << where << ": receiver " << c;
                        EXPECT_EQ(channel.num_slots, receivers[c].num_slots) << where << ": receiver " << c;
                    }

                    // The peer's published receivers, or this router's own when the peer has none published
                    const auto* peer_layout = builder_context.find_router_channel_layout(peer_node, peer_chan);
                    const auto peer_receivers =
                        in_kernel_order((peer_layout != nullptr ? *peer_layout : layout).receivers);
                    ASSERT_EQ(arg("REMOTE_ALLOC_NUM_ENTRIES"), peer_receivers.size()) << where;
                    // The remote block (REMOTE_ALLOC_*) holds the peer's receivers, where this router's senders write.
                    for (size_t c = 0; c < kernel_receivers; ++c) {
                        const uint32_t index = arg(fmt::format("REMOTE_RECEIVER_CH_{}_ALLOC_ENTRY", c));
                        ASSERT_LT(index, peer_receivers.size()) << where << ": remote receiver " << c;
                        EXPECT_EQ(arg(fmt::format("REMOTE_ALLOC_ENTRY_{}_BASE", index)), peer_receivers[c].base_address)
                            << where << ": remote receiver " << c;
                        EXPECT_EQ(arg(fmt::format("REMOTE_ALLOC_ENTRY_{}_SLOTS", index)), peer_receivers[c].num_slots)
                            << where << ": remote receiver " << c;
                    }

                    // Every VC's downstream sender slot count is emitted, connected or not (the kernel reads them all).
                    for (size_t vc = 0; vc < arg("MAX_NUM_RECEIVER_CHANNELS"); ++vc) {
                        EXPECT_TRUE(args.contains(fmt::format("VC{}_DOWNSTREAM_SENDER_NUM_BUFFERS", vc))) << where;
                    }

                    // Per-channel args are emitted at every index of the kernel's tables (the router's maximum
                    // sender count, the fabric's maximum receiver count), padded past its own channels, and none past
                    // the tables.
                    const auto expect_emitted_per_channel = [&](std::string_view pattern, size_t count) {
                        for (size_t c = 0; c <= count; ++c) {
                            const std::string name = fmt::format(fmt::runtime(pattern), c);
                            EXPECT_EQ(args.contains(name), c < count) << where << ": " << name;
                        }
                    };
                    const size_t max_sender_channels = builder.get_router_shape().max_sender_channels;
                    ASSERT_LE(kernel_sender_positions, max_sender_channels) << where;
                    for (const std::string_view pattern :
                         {"LOCAL_SENDER_CH_{}_CONN_INFO_ADDR",
                          "IS_SENDER_CHANNEL_{}_SERVICED",
                          "SENDER_CH_{}_LIVE_CHECK_SKIP",
                          "SENDER_CH_{}_WAIT_STATIC_CONNECTION",
                          "SENDER_CH_{}_WORKER_CONNECTION_SEMAPHORE_ADDR",
                          "SENDER_CH_{}_IS_WORKER_CHANNEL",
                          "SENDER_CH_{}_IS_INJECTION",
                          "SENDER_CH_{}_ACK_NOC_ID",
                          "SENDER_CH_{}_ACK_CMD_BUF_ID"}) {
                        expect_emitted_per_channel(pattern, max_sender_channels);
                    }
                    for (const std::string_view pattern :
                         {"IS_RECEIVER_CHANNEL_{}_SERVICED",
                          "RX_CH_{}_FWD_NOC_ID",
                          "RX_CH_{}_FWD_DATA_CMD_BUF_ID",
                          "RX_CH_{}_FWD_SYNC_CMD_BUF_ID",
                          "RX_CH_{}_LOCAL_WRITE_NOC_ID",
                          "RX_CH_{}_LOCAL_WRITE_CMD_BUF_ID",
                          "RX_CH_{}_COMPLETION_GROUP_SIZE",
                          "RX_CH_{}_NUM_TRIDS",
                          "RX_CH_{}_TRID_START"}) {
                        expect_emitted_per_channel(pattern, builder_config::num_max_receiver_channels);
                    }
                    // The landing flags exist only on 2D routers (the kernel reads them under FABRIC_2D).
                    expect_emitted_per_channel(
                        "IS_RECEIVER_CHANNEL_{}_INTERMESH_INGRESS",
                        fabric_context.is_2D_routing_enabled() ? builder_config::num_max_receiver_channels : 0);
                }
            }
        }
        mesh->close();
        SetFabricConfig(FabricConfig::DISABLED);
        EXPECT_GT(routers, 0u) << enchantum::to_string(fabric_config);
    }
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
