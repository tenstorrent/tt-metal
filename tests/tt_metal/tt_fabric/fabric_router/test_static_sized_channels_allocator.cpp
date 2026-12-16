// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "tt_metal/fabric/builder/fabric_static_sized_channels_allocator.hpp"
#include "impl/context/metal_context.hpp"

namespace tt::tt_fabric {
namespace {

// Use the arch of the silicon under test. TODO: query the fixture's MetalEnv once tests hold one.
FabricEriscDatamoverOptions silicon_options() {
    return FabricEriscDatamoverOptions{.arch = tt::tt_metal::MetalContext::instance().hal().get_arch()};
}

// The slot counts the allocator gave, summed over every channel.
size_t total_slots(
    const FabricStaticSizedChannelsAllocator& allocator,
    const std::array<size_t, builder_config::MAX_NUM_VCS>& sender_channels,
    const std::array<size_t, builder_config::MAX_NUM_VCS>& receiver_channels) {
    size_t slots = 0;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (size_t channel = 0; channel < sender_channels[vc]; ++channel) {
            slots += allocator.get_sender_channel_number_of_slots(vc, channel);
        }
        for (size_t channel = 0; channel < receiver_channels[vc]; ++channel) {
            slots += allocator.get_receiver_channel_number_of_slots(vc, channel);
        }
    }
    return slots;
}

// Both arches use every whole slot (Blackhole's staged allocator; Wormhole's per-VC table with the spare slots spread
// over VC0's sender channels), give a VC's forwarding channels one count (an upstream router keeps one downstream
// buffer count per VC) and give receivers a power of 2.
TEST(FabricStaticSizedChannelsAllocatorTest, MeshUsesEverySlot) {
    constexpr size_t channel_buffer_size = 14432;
    constexpr size_t available_space = 360800;
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> sender_channels = {4, 3, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> receiver_channels = {1, 1, 0};
    const std::vector<MemoryRegion> memory_regions = {{0, available_space}};

    for (const auto topology : {Topology::Mesh, Topology::Torus}) {
        const FabricStaticSizedChannelsAllocator allocator(
            topology,
            silicon_options(),
            sender_channels,
            receiver_channels,
            channel_buffer_size,
            available_space,
            memory_regions);

        // VC0's channel 0 is its worker; the rest of VC0's senders and all of VC1's forward.
        for (size_t channel = 2; channel < sender_channels[0]; ++channel) {
            EXPECT_EQ(
                allocator.get_sender_channel_number_of_slots(0, channel),
                allocator.get_sender_channel_number_of_slots(0, 1));
        }
        for (size_t channel = 1; channel < sender_channels[1]; ++channel) {
            EXPECT_EQ(
                allocator.get_sender_channel_number_of_slots(1, channel),
                allocator.get_sender_channel_number_of_slots(1, 0));
        }
        for (size_t vc = 0; vc < 2; ++vc) {
            const size_t receiver_slots = allocator.get_receiver_channel_number_of_slots(vc, 0);
            EXPECT_TRUE(receiver_slots != 0 && (receiver_slots & (receiver_slots - 1)) == 0) << receiver_slots;
        }
        EXPECT_EQ(total_slots(allocator, sender_channels, receiver_channels), available_space / channel_buffer_size);
    }
}

TEST(FabricStaticSizedChannelsAllocatorTest, MeshCapsLocalWorkerInjectionDepth) {
    // Worker injection depth stays capped no matter how much buffering space is available.
    constexpr size_t channel_buffer_size = 14432;
    constexpr size_t available_space = channel_buffer_size * 10000;
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> sender_channels = {4, 3, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> receiver_channels = {1, 1, 0};
    const std::vector<MemoryRegion> memory_regions = {{0, available_space}};

    const FabricStaticSizedChannelsAllocator allocator(
        Topology::Torus,
        silicon_options(),
        sender_channels,
        receiver_channels,
        channel_buffer_size,
        available_space,
        memory_regions);

    EXPECT_EQ(allocator.get_sender_channel_number_of_slots(0, 0), MAX_CHANNEL_BUFFER_SLOTS);
}

TEST(FabricStaticSizedChannelsAllocatorTest, RingUsesEverySlot) {
    constexpr size_t channel_buffer_size = 14384;
    constexpr size_t available_space = 366656;
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> sender_channels = {2, 0, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> receiver_channels = {1, 0, 0};
    const std::vector<MemoryRegion> memory_regions = {{0, available_space}};

    const FabricStaticSizedChannelsAllocator allocator(
        Topology::Ring,
        silicon_options(),
        sender_channels,
        receiver_channels,
        channel_buffer_size,
        available_space,
        memory_regions);

    // 25 slots: the receiver 8, the worker and the forwarding channel 8 and 9 between them, whichever gets the odd one.
    EXPECT_EQ(allocator.get_receiver_channel_number_of_slots(0, 0), 8);
    const size_t worker = allocator.get_sender_channel_number_of_slots(0, 0);
    const size_t forwarding = allocator.get_sender_channel_number_of_slots(0, 1);
    EXPECT_EQ(worker + forwarding, 17);
    EXPECT_LE(std::max(worker, forwarding) - std::min(worker, forwarding), 1u);
    EXPECT_EQ(total_slots(allocator, sender_channels, receiver_channels), available_space / channel_buffer_size);
}

// A router with fewer sender channels than the fabric allocates for keeps the fabric's slot counts but lays out only
// its own channels: its buffers end sooner and its receivers move down, which is why a link peer reads them from the
// router's published layout rather than its own.
TEST(FabricStaticSizedChannelsAllocatorTest, RouterLaysOutOnlyItsChannels) {
    constexpr size_t channel_buffer_size = 14432;
    constexpr size_t available_space = 360800;
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> fabric_senders = {5, 4, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> router_senders = {4, 3, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> receiver_channels = {1, 1, 0};
    constexpr size_t region_start = 0x1000;
    const std::vector<MemoryRegion> memory_regions = {{region_start, available_space}};

    const FabricStaticSizedChannelsAllocator fabric(
        Topology::Mesh,
        silicon_options(),
        fabric_senders,
        receiver_channels,
        channel_buffer_size,
        available_space,
        memory_regions);
    const FabricStaticSizedChannelsAllocator router(fabric, router_senders);
    const RouterChannelLayout layout = router.get_layout();

    size_t next_address = region_start;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        ASSERT_EQ(layout.senders[vc].size(), router_senders[vc]);
        for (size_t channel = 0; channel < router_senders[vc]; ++channel) {
            EXPECT_EQ(layout.senders[vc][channel].num_slots, fabric.get_sender_channel_number_of_slots(vc, channel));
            EXPECT_EQ(layout.senders[vc][channel].base_address, next_address);
            next_address += layout.senders[vc][channel].num_slots * channel_buffer_size;
        }
    }
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        ASSERT_EQ(layout.receivers[vc].size(), receiver_channels[vc]);
        for (size_t channel = 0; channel < receiver_channels[vc]; ++channel) {
            EXPECT_EQ(
                layout.receivers[vc][channel].num_slots, fabric.get_receiver_channel_number_of_slots(vc, channel));
            EXPECT_EQ(layout.receivers[vc][channel].base_address, next_address);
            EXPECT_LT(next_address, fabric.get_receiver_channel_base_address(vc, channel));
            next_address += layout.receivers[vc][channel].num_slots * channel_buffer_size;
        }
    }
    EXPECT_EQ(router.get_channel_buffers_end_address(), next_address);
    EXPECT_LT(router.get_channel_buffers_end_address(), fabric.get_channel_buffers_end_address());

    // A router with the fabric's channels has the fabric's layout.
    const FabricStaticSizedChannelsAllocator full_router(fabric, fabric_senders);
    EXPECT_EQ(full_router.get_channel_buffers_end_address(), fabric.get_channel_buffers_end_address());
    EXPECT_EQ(full_router.get_receiver_channel_base_address(1, 0), fabric.get_receiver_channel_base_address(1, 0));
}

// A router built from a layout (a fabric graph's placement) takes it as is, and rejects one that doesn't fit.
TEST(FabricStaticSizedChannelsAllocatorTest, RouterFromLayout) {
    constexpr size_t channel_buffer_size = 14432;
    constexpr size_t available_space = 360800;
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> fabric_senders = {5, 4, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> receiver_channels = {1, 1, 0};
    const std::vector<MemoryRegion> memory_regions = {{0x1000, available_space}};
    const FabricStaticSizedChannelsAllocator fabric(
        Topology::Mesh,
        silicon_options(),
        fabric_senders,
        receiver_channels,
        channel_buffer_size,
        available_space,
        memory_regions);
    const FabricStaticSizedChannelsAllocator router(fabric, {4, 3, 0});
    const RouterChannelLayout layout = router.get_layout();

    const FabricStaticSizedChannelsAllocator from_layout(fabric, layout);
    const RouterChannelLayout round_trip = from_layout.get_layout();
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (const auto& [mine, theirs] :
             {std::pair{&layout.senders[vc], &round_trip.senders[vc]},
              std::pair{&layout.receivers[vc], &round_trip.receivers[vc]}}) {
            ASSERT_EQ(mine->size(), theirs->size());
            for (size_t i = 0; i < mine->size(); ++i) {
                EXPECT_EQ((*mine)[i].base_address, (*theirs)[i].base_address);
                EXPECT_EQ((*mine)[i].num_slots, (*theirs)[i].num_slots);
            }
        }
    }
    EXPECT_EQ(from_layout.get_channel_buffers_end_address(), router.get_channel_buffers_end_address());

    auto missing_receiver = layout;
    missing_receiver.receivers[1].clear();
    EXPECT_ANY_THROW(FabricStaticSizedChannelsAllocator(fabric, missing_receiver));

    auto past_l1 = layout;
    past_l1.receivers[0][0].base_address = 0xF0000000;
    EXPECT_ANY_THROW(FabricStaticSizedChannelsAllocator(fabric, past_l1));

    auto too_many_senders = layout;
    too_many_senders.senders[0].resize(fabric_senders[0] + 1, layout.senders[0][0]);
    EXPECT_ANY_THROW(FabricStaticSizedChannelsAllocator(fabric, too_many_senders));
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

uint32_t named_arg(const std::unordered_map<std::string, uint32_t>& named_args, const std::string& name) {
    const auto it = named_args.find(name);
    EXPECT_NE(it, named_args.end()) << name << " not emitted";
    return it == named_args.end() ? 0xFFFFFFFF : it->second;
}

// A router with fewer senders than the kernel has positions: its senders take entries 0.., in the kernel's compact
// order, its receivers the entries after them, and the kernel's positions past its senders an empty entry.
TEST(FabricStaticSizedChannelsAllocatorTest, ChannelAllocationArgs) {
    constexpr size_t channel_buffer_size = 14432;
    constexpr size_t available_space = 360800;
    // Mimicking fabric-wide sender counts
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> fabric_senders = {5, 4, 0};
    // Fabric-wide sender counts that have been trimmed to what this router needs
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> router_senders = {4, 3, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> receiver_channels = {1, 1, 0};
    constexpr size_t kernel_sender_positions = 9;  // the fabric's sender count, 5 + 4 + 0 = 9
    constexpr size_t kernel_receivers = 2;
    const std::vector<MemoryRegion> memory_regions = {{0x1000, available_space}};
    const FabricStaticSizedChannelsAllocator fabric(
        Topology::Mesh,
        silicon_options(),
        fabric_senders,
        receiver_channels,
        channel_buffer_size,
        available_space,
        memory_regions);
    const FabricStaticSizedChannelsAllocator router(fabric, router_senders);
    const RouterChannelLayout layout = router.get_layout();
    const auto senders = in_kernel_order(layout.senders);
    const auto receivers = in_kernel_order(layout.receivers);
    ASSERT_EQ(senders.size(), 7u);
    ASSERT_EQ(receivers.size(), kernel_receivers);

    std::unordered_map<std::string, uint32_t> args;
    router.emit_channel_allocations_ct_args(args, router_senders, kernel_sender_positions, kernel_receivers);

    // 7 senders, 2 receivers and the empty entry
    constexpr uint32_t empty_entry = 9;
    EXPECT_EQ(named_arg(args, "LOCAL_ALLOC_NUM_ENTRIES"), 10u);
    for (size_t c = 0; c < senders.size(); ++c) {
        EXPECT_EQ(named_arg(args, fmt::format("SENDER_CH_{}_ALLOC_ENTRY", c)), c);
        EXPECT_EQ(named_arg(args, fmt::format("LOCAL_ALLOC_ENTRY_{}_BASE", c)), senders[c].base_address);
        EXPECT_EQ(named_arg(args, fmt::format("LOCAL_ALLOC_ENTRY_{}_SLOTS", c)), senders[c].num_slots);
    }
    for (size_t c = senders.size(); c < kernel_sender_positions; ++c) {
        EXPECT_EQ(named_arg(args, fmt::format("SENDER_CH_{}_ALLOC_ENTRY", c)), empty_entry);
    }
    EXPECT_EQ(named_arg(args, fmt::format("LOCAL_ALLOC_ENTRY_{}_BASE", empty_entry)), 0u);
    EXPECT_EQ(named_arg(args, fmt::format("LOCAL_ALLOC_ENTRY_{}_SLOTS", empty_entry)), 0u);
    for (size_t c = 0; c < receivers.size(); ++c) {
        const size_t entry = senders.size() + c;
        EXPECT_EQ(named_arg(args, fmt::format("RECEIVER_CH_{}_ALLOC_ENTRY", c)), entry);
        EXPECT_EQ(named_arg(args, fmt::format("LOCAL_ALLOC_ENTRY_{}_BASE", entry)), receivers[c].base_address);
        EXPECT_EQ(named_arg(args, fmt::format("LOCAL_ALLOC_ENTRY_{}_SLOTS", entry)), receivers[c].num_slots);
    }
    // Nothing else: the count, 10 entries of two args, a map arg per kernel sender position and receiver
    EXPECT_EQ(args.size(), 1 + 10 * 2 + kernel_sender_positions + kernel_receivers);

    // A router with all the fabric's senders fills every kernel position and needs no empty entry.
    const FabricStaticSizedChannelsAllocator full_router(fabric, fabric_senders);
    std::unordered_map<std::string, uint32_t> full_args;
    full_router.emit_channel_allocations_ct_args(full_args, fabric_senders, kernel_sender_positions, kernel_receivers);
    EXPECT_EQ(named_arg(full_args, "LOCAL_ALLOC_NUM_ENTRIES"), kernel_sender_positions + kernel_receivers);
    EXPECT_EQ(named_arg(full_args, "SENDER_CH_8_ALLOC_ENTRY"), 8u);
    EXPECT_EQ(named_arg(full_args, "RECEIVER_CH_0_ALLOC_ENTRY"), kernel_sender_positions);
}

// The kernel's counts must match the allocator's: per VC for the senders it services (its numbering is per VC, so equal
// totals aren't enough), at least as many sender positions, and exactly as many receivers.
TEST(FabricStaticSizedChannelsAllocatorTest, ChannelAllocationArgsRejectKernelCountMismatch) {
    constexpr size_t channel_buffer_size = 14432;
    constexpr size_t available_space = 360800;
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> fabric_senders = {5, 4, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> router_senders = {4, 3, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> receiver_channels = {1, 1, 0};
    const std::vector<MemoryRegion> memory_regions = {{0x1000, available_space}};
    const FabricStaticSizedChannelsAllocator fabric(
        Topology::Mesh,
        silicon_options(),
        fabric_senders,
        receiver_channels,
        channel_buffer_size,
        available_space,
        memory_regions);
    const FabricStaticSizedChannelsAllocator router(fabric, router_senders);
    std::unordered_map<std::string, uint32_t> args;

    EXPECT_NO_THROW(router.emit_channel_allocations_ct_args(args, router_senders, 9, 2));
    // Same total (7), split differently
    EXPECT_ANY_THROW(router.emit_channel_allocations_ct_args(args, {3, 4, 0}, 9, 2));
    // Fewer kernel positions than senders
    EXPECT_ANY_THROW(router.emit_channel_allocations_ct_args(args, router_senders, 6, 2));
    // Receiver counts differ
    EXPECT_ANY_THROW(router.emit_channel_allocations_ct_args(args, router_senders, 9, 1));
    EXPECT_ANY_THROW(router.emit_channel_allocations_ct_args(args, router_senders, 9, 3));
}

// The link peer's receivers, which the router's senders write into: one entry each, receiver channel c on entry c, no
// senders. A peer whose receivers don't match the router's is rejected.
TEST(FabricStaticSizedChannelsAllocatorTest, PeerReceiverAllocationArgs) {
    constexpr size_t channel_buffer_size = 14432;
    constexpr size_t available_space = 360800;
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> fabric_senders = {5, 4, 0};
    constexpr std::array<size_t, builder_config::MAX_NUM_VCS> receiver_channels = {1, 1, 0};
    constexpr size_t kernel_receivers = 2;
    const std::vector<MemoryRegion> memory_regions = {{0x1000, available_space}};
    const FabricStaticSizedChannelsAllocator fabric(
        Topology::Mesh,
        silicon_options(),
        fabric_senders,
        receiver_channels,
        channel_buffer_size,
        available_space,
        memory_regions);
    const FabricStaticSizedChannelsAllocator router(fabric, {5, 4, 0});
    // A peer with fewer senders, so its receivers sit lower than this router's
    const RouterChannelLayout peer_layout = FabricStaticSizedChannelsAllocator(fabric, {4, 3, 0}).get_layout();
    const auto peer_receivers = in_kernel_order(peer_layout.receivers);
    ASSERT_EQ(peer_receivers.size(), kernel_receivers);
    ASSERT_NE(peer_receivers[0].base_address, router.get_receiver_channel_base_address(0, 0));

    std::unordered_map<std::string, uint32_t> args;
    emit_peer_receiver_allocations_ct_args(args, peer_layout, router, kernel_receivers);
    EXPECT_EQ(named_arg(args, "REMOTE_ALLOC_NUM_ENTRIES"), kernel_receivers);
    for (size_t c = 0; c < kernel_receivers; ++c) {
        EXPECT_EQ(named_arg(args, fmt::format("REMOTE_RECEIVER_CH_{}_ALLOC_ENTRY", c)), c);
        EXPECT_EQ(named_arg(args, fmt::format("REMOTE_ALLOC_ENTRY_{}_BASE", c)), peer_receivers[c].base_address);
        EXPECT_EQ(named_arg(args, fmt::format("REMOTE_ALLOC_ENTRY_{}_SLOTS", c)), peer_receivers[c].num_slots);
    }
    // The count, two entries of two args, a map arg per receiver
    EXPECT_EQ(args.size(), 1 + kernel_receivers * 2 + kernel_receivers);

    auto peer_missing_receiver = peer_layout;
    peer_missing_receiver.receivers[1].clear();
    std::unordered_map<std::string, uint32_t> rejected;
    EXPECT_ANY_THROW(emit_peer_receiver_allocations_ct_args(rejected, peer_missing_receiver, router, kernel_receivers));
}

}  // namespace
}  // namespace tt::tt_fabric
