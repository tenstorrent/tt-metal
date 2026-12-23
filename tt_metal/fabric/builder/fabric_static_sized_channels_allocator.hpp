// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "fabric_channel_allocator.hpp"

#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/fabric/builder/router_channel_layouts.hpp"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include <array>
#include <optional>
#include <cstdint>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace tt::tt_fabric {

/**
 * Static-sized channels allocator implementation.
 * The `FabricStaticSizedChannelsAllocator` allocates memory for statically sized sender(outbound)
 * and receiver (inbound) fabric router channels. The entire set of channels do not need to be
 * contiguous in memory with each other. However, each individual channel must be contiguous in
 * memory.
 *
 * Each channel is a sequence of 1 or more buffer slots (i.e. packet slots)
 *
 * Supports multiple Virtual Channels (VCs) where each VC has its own set of sender/receiver channels.
 */
class FabricStaticSizedChannelsAllocator : public FabricChannelAllocator {
public:
    FabricStaticSizedChannelsAllocator(
        tt::tt_fabric::Topology topology,
        const FabricEriscDatamoverOptions& options,
        const std::array<size_t, builder_config::MAX_NUM_VCS>& num_used_sender_channels_per_vc,
        const std::array<size_t, builder_config::MAX_NUM_VCS>& num_used_receiver_channels_per_vc,
        size_t channel_buffer_size_bytes,
        size_t available_channel_buffering_space,
        const std::vector<MemoryRegion>& memory_regions);

    // One router's allocation: the sender channels it has, laid out from the start of the buffer region, with the
    // reference's slot counts and receivers. Slot counts stay the fabric's: an upstream router keeps one downstream
    // buffer count per VC (router_downstream.hpp), so the forwarding channels it feeds must agree across routers.
    FabricStaticSizedChannelsAllocator(
        const FabricStaticSizedChannelsAllocator& reference,
        const std::array<size_t, builder_config::MAX_NUM_VCS>& num_sender_channels_per_vc);

    // The reference's channels at the addresses `layout` gives them (a fabric graph's placement).
    FabricStaticSizedChannelsAllocator(
        const FabricStaticSizedChannelsAllocator& reference, const RouterChannelLayout& layout);

    RouterChannelLayout get_layout() const;

    /**
     * Emit the router's channel allocations as named CT args, for the router kernel's channel counts:
     * - kernel_sender_channels_per_vc: the senders the kernel services in each VC (ACTUAL_VC{v}_SENDER_CHANNELS);
     *   must equal this allocator's per VC.
     * - num_kernel_sender_positions: the kernel's sender channel positions (NUM_SENDER_CHANNELS), serviced or not;
     *   positions past the allocated senders map to an empty entry.
     * - num_kernel_receiver_channels: the kernel's receiver channels (NUM_RECEIVER_CHANNELS); must equal this
     *   allocator's.
     */
    void emit_channel_allocations_ct_args(
        std::unordered_map<std::string, uint32_t>& named_args,
        const std::array<size_t, builder_config::MAX_NUM_VCS>& kernel_sender_channels_per_vc,
        size_t num_kernel_sender_positions,
        size_t num_kernel_receiver_channels) const;

    /**
     * Get the number of slots for a specific sender channel in a VC.
     * @param vc_id Virtual Channel ID (0 or 1)
     * @param channel_id Channel ID within the VC
     * @return Number of slots
     */
    size_t get_sender_channel_number_of_slots(size_t vc_id, size_t channel_id) const;

    /**
     * Get the base address for a specific sender channel in a VC.
     * @param vc_id Virtual Channel ID (0 or 1)
     * @param channel_id Channel ID within the VC
     * @return Base address
     */
    size_t get_sender_channel_base_address(size_t vc_id, size_t channel_id) const;

    /**
     * Get the number of slots for a specific receiver channel in a VC.
     * @param vc_id Virtual Channel ID (0 or 1)
     * @param channel_id Channel ID within the VC
     * @return Number of slots
     */
    size_t get_receiver_channel_number_of_slots(size_t vc_id, size_t channel_id) const;

    /**
     * Get the base address for a specific receiver channel in a VC.
     * @param vc_id Virtual Channel ID (0 or 1)
     * @param channel_id Channel ID within the VC
     * @return Base address
     */
    size_t get_receiver_channel_base_address(size_t vc_id, size_t channel_id) const;

    size_t get_num_sender_channels(size_t vc_id) const {
        TT_FATAL(
            vc_id < builder_config::MAX_NUM_VCS, "VC ID {} out of bounds (max {})", vc_id, builder_config::MAX_NUM_VCS);
        return num_used_sender_channels_per_vc[vc_id];
    }
    size_t get_num_receiver_channels(size_t vc_id) const {
        TT_FATAL(
            vc_id < builder_config::MAX_NUM_VCS, "VC ID {} out of bounds (max {})", vc_id, builder_config::MAX_NUM_VCS);
        return num_used_receiver_channels_per_vc[vc_id];
    }

    // One past the last byte of the local channel buffers.
    size_t get_channel_buffers_end_address() const { return channel_buffers_end_address; }

    // Legacy getters (assume VC0 for backward compatibility)
    size_t get_sender_channel_number_of_slots(size_t channel_id) const {
        return get_sender_channel_number_of_slots(0, channel_id);
    }
    size_t get_sender_channel_base_address(size_t channel_id) const {
        return get_sender_channel_base_address(0, channel_id);
    }
    size_t get_receiver_channel_number_of_slots(size_t channel_id) const {
        return get_receiver_channel_number_of_slots(0, channel_id);
    }
    size_t get_receiver_channel_base_address(size_t channel_id) const {
        return get_receiver_channel_base_address(0, channel_id);
    }
    // For total counts: return sum across all VCs
    size_t get_num_sender_channels() const {
        size_t total = 0;
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            total += num_used_sender_channels_per_vc[vc];
        }
        return total;
    }
    size_t get_num_receiver_channels() const {
        size_t total = 0;
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            total += num_used_receiver_channels_per_vc[vc];
        }
        return total;
    }

    // Override virtual print method from base class
    void print(std::ostream& os) const override;

private:
    void assign_base_addresses();
    /*
     * Helper function that decides the number of buffer slots for each channel per VC.
     */
    void configure_buffer_slots_helper(
        tt::tt_fabric::Topology topology,
        const tt::tt_fabric::FabricEriscDatamoverOptions& options,
        std::array<
            std::array<size_t, tt::tt_fabric::builder_config::num_max_sender_channels>,
            builder_config::MAX_NUM_VCS>& num_sender_buffer_slots_per_vc,
        std::array<
            std::array<size_t, tt::tt_fabric::builder_config::num_max_receiver_channels>,
            builder_config::MAX_NUM_VCS>& num_receiver_buffer_slots_per_vc);

    // Blackhole: the staged slot allocator's counts (fabric_slot_allocator.hpp), for the channels this router builds.
    void configure_staged_buffer_slots(
        Topology topology,
        std::array<std::array<size_t, builder_config::num_max_sender_channels>, builder_config::MAX_NUM_VCS>&
            num_sender_buffer_slots_per_vc,
        std::array<std::array<size_t, builder_config::num_max_receiver_channels>, builder_config::MAX_NUM_VCS>&
            num_receiver_buffer_slots_per_vc);

    // Configuration parameters
    std::array<size_t, builder_config::MAX_NUM_VCS> num_used_sender_channels_per_vc = {};
    std::array<size_t, builder_config::MAX_NUM_VCS> num_used_receiver_channels_per_vc = {};
    size_t channel_buffer_size_bytes = 0;
    size_t available_channel_buffering_space = 0;
    size_t max_l1_loading_size = 0;
    size_t buffer_region_start = 0;
    // One past the last byte of the last channel buffer.
    size_t channel_buffers_end_address = 0;

    // Tensix configuration channel counts
    static constexpr size_t num_sender_channels_with_tensix_config =
        builder_config::num_sender_channels_with_tensix_config;

    // Channel size and buffer information per VC (VC × channel)
    std::array<std::array<std::size_t, builder_config::num_max_sender_channels>, builder_config::MAX_NUM_VCS>
        sender_channels_size_bytes = {};
    std::array<std::array<std::size_t, builder_config::num_max_receiver_channels>, builder_config::MAX_NUM_VCS>
        receiver_channels_size_bytes = {};
    std::array<std::array<size_t, builder_config::num_max_sender_channels>, builder_config::MAX_NUM_VCS>
        sender_channels_num_buffers = {};
    std::array<std::array<size_t, builder_config::num_max_receiver_channels>, builder_config::MAX_NUM_VCS>
        receiver_channels_num_buffers = {};

    // Base addresses per VC
    std::array<std::array<size_t, builder_config::num_max_sender_channels>, builder_config::MAX_NUM_VCS>
        sender_channels_base_address = {};
    std::array<std::array<size_t, builder_config::num_max_receiver_channels>, builder_config::MAX_NUM_VCS>
        receiver_channels_base_address = {};
};

// The link peer's receiver each of this router's sender VCs writes into: its first slot address and slot count on the
// peer, by the sender's VC (one endpoint per sender VC, whatever the receiver's position on the peer); none where the
// VC's senders need no peer receiver.
using PeerReceiversBySenderVc = std::array<std::optional<RouterChannelLayout::Channel>, builder_config::MAX_NUM_VCS>;

// REMOTE_RECEIVER_VC_<v>_ALLOC_ENTRY for a sender VC with no peer receiver (the kernel refuses to read it)
inline constexpr uint32_t kNoRemoteReceiver = 0xff;

// Each sender VC's peer receiver from the peer's published layout. A VC with senders needs the peer's receiver of the
// same VC, exactly one: absent or ambiguous is refused. A VC without senders needs none, whatever the peer has. An
// inter-domain router writes every VC into the peer domain's VC2 receiver, whose values arrive at connect: the layout's
// VC2 receiver, where there is one, is a stand-in, never required.
PeerReceiversBySenderVc resolve_peer_receivers(
    const RouterChannelLayout& peer_layout,
    const std::array<size_t, builder_config::MAX_NUM_VCS>& sender_channels_per_vc,
    bool inter_domain);

// The remote allocation block as named CT args: one entry per resolved sender VC, in VC order
// (REMOTE_ALLOC_ENTRY_<e>_BASE/_SLOTS), and each VC's entry (REMOTE_RECEIVER_VC_<v>_ALLOC_ENTRY, kNoRemoteReceiver
// where none).
void emit_peer_receiver_allocations_ct_args(
    std::unordered_map<std::string, uint32_t>& named_args, const PeerReceiversBySenderVc& receivers);

// Implementation of virtual print method
inline void FabricStaticSizedChannelsAllocator::print(std::ostream& os) const {
    os << "FabricStaticSizedChannelsAllocator {\n";

    // Configuration parameters
    os << "  Configuration:\n";
    os << "    num_used_sender_channels_per_vc: [";
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        if (vc > 0) {
            os << ", ";
        }
        os << num_used_sender_channels_per_vc[vc];
    }
    os << "]\n";
    os << "    num_used_receiver_channels_per_vc: [";
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        if (vc > 0) {
            os << ", ";
        }
        os << num_used_receiver_channels_per_vc[vc];
    }
    os << "]\n";
    os << "    channel_buffer_size_bytes: " << channel_buffer_size_bytes << " B\n";
    os << "    available_channel_buffering_space: " << available_channel_buffering_space << " B\n";
    os << "    buffer_region_start: 0x" << std::hex << buffer_region_start << std::dec << "\n";
    os << "    max_l1_loading_size: 0x" << std::hex << max_l1_loading_size << std::dec << "\n";

    // Per-VC channel information
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        os << "  VC" << vc << ":\n";

        // Sender channels for this VC
        if (num_used_sender_channels_per_vc[vc] > 0) {
            os << "    Sender Channels:\n";
            for (size_t i = 0; i < num_used_sender_channels_per_vc[vc]; ++i) {
                os << "      Channel " << i << ":\n";
                os << "        base_address: 0x" << std::hex << sender_channels_base_address[vc][i] << std::dec << "\n";
                os << "        num_buffers: " << sender_channels_num_buffers[vc][i] << "\n";
                os << "        size_bytes: " << sender_channels_size_bytes[vc][i] << " B\n";
            }
        }

        // Receiver channels for this VC
        if (num_used_receiver_channels_per_vc[vc] > 0) {
            os << "    Receiver Channels:\n";
            for (size_t i = 0; i < num_used_receiver_channels_per_vc[vc]; ++i) {
                os << "      Channel " << i << ":\n";
                os << "        base_address: 0x" << std::hex << receiver_channels_base_address[vc][i] << std::dec << "\n";
                os << "        num_buffers: " << receiver_channels_num_buffers[vc][i] << "\n";
                os << "        size_bytes: " << receiver_channels_size_bytes[vc][i] << " B\n";
            }
        }
    }

    os << "}";
}

}  // namespace tt::tt_fabric
