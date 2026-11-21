// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/builder/connection_writer_adapter.hpp"
#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_tensix_builder.hpp"

#include <fmt/format.h>
#include <hostdevcommon/fabric_common.h>

namespace tt::tt_fabric {

StaticSizedChannelConnectionWriterAdapter::StaticSizedChannelConnectionWriterAdapter(
    const FabricBuilderContext& builder_context,
    FabricStaticSizedChannelsAllocator& /*allocator*/,
    tt::tt_fabric::Topology topology,
    eth_chan_directions my_direction) :
    builder_context_(builder_context),
    is_2D_routing(topology == tt::tt_fabric::Topology::Mesh || topology == tt::tt_fabric::Topology::Torus),
    my_direction(my_direction) {}

void StaticSizedChannelConnectionWriterAdapter::add_downstream_connection(
    const SenderWorkerAdapterSpec& adapter_spec,
    uint32_t inbound_vc_idx,
    uint32_t sender_channel_idx,
    uint32_t sender_channel_vc_relative_idx,
    eth_chan_directions downstream_direction,
    tt::tt_metal::CoreCoord downstream_noc_xy,
    bool is_2D_routing) {
    // Track connections per VC for packing
    downstream_edms_connected_by_vc.at(inbound_vc_idx)
        .push_back({downstream_direction, tt::tt_metal::CoreCoord(downstream_noc_xy.x, downstream_noc_xy.y)});

    if (is_2D_routing) {
        // Calculate compact index based on downstream_direction relative to my_direction
        // The compact index excludes the router's own direction
        // For EAST router  (my_direction=0): WEST(1)→0, NORTH(2)→1, SOUTH(3)→2, Z(4)->3
        // For WEST router  (my_direction=1): EAST(0)→0, NORTH(2)→1, SOUTH(3)→2, Z(4)->3
        // For NORTH router (my_direction=2): EAST(0)→0, WEST(1)→1,  SOUTH(3)→2, Z(4)->3
        // For SOUTH router (my_direction=3): EAST(0)→0, WEST(1)→1,  NORTH(2)→2, Z(4)->3
        // For Z router     (my_direction=4): EAST(0)→0, WEST(1)→1,  NORTH(2)→2, SOUTH(3)→3
        size_t compact_index = get_receiver_channel_compact_index(my_direction, downstream_direction);
        this->downstream_edms_connected_by_vc_mask.at(inbound_vc_idx) |= (1 << compact_index);
        this->downstream_sender_channel_ids.at(inbound_vc_idx).at(compact_index) = sender_channel_idx;
        this->downstream_sender_vc_relative_channel_ids.at(inbound_vc_idx).at(compact_index) =
            sender_channel_vc_relative_idx;

        // Store addresses indexed by [vc_idx][compact_index]
        // NOTE: For single-target turns, this works fine (one connection per compact_index)
        // For the boundary router's multi-target fanout, we'll use vc_to_downstreams_ instead
        this->downstream_edm_buffer_base_addresses.at(inbound_vc_idx).at(compact_index) =
            adapter_spec.edm_buffer_base_addr;
        this->downstream_edm_worker_registration_addresses.at(inbound_vc_idx).at(compact_index) =
            adapter_spec.edm_connection_handshake_addr;
        this->downstream_edm_worker_location_info_addresses.at(inbound_vc_idx).at(compact_index) =
            adapter_spec.edm_worker_location_info_addr;
        this->downstream_edm_buffer_index_semaphore_addresses.at(inbound_vc_idx).at(compact_index) =
            adapter_spec.buffer_index_semaphore_id;
    } else {
        this->downstream_edms_connected_by_vc_mask.at(inbound_vc_idx) = 1;
        this->downstream_sender_vc_relative_channel_ids.at(inbound_vc_idx).at(0) = sender_channel_vc_relative_idx;

        // For 1D, store at compact index 0
        this->downstream_edm_buffer_base_addresses.at(inbound_vc_idx).at(0) = adapter_spec.edm_buffer_base_addr;
        this->downstream_edm_worker_registration_addresses.at(inbound_vc_idx).at(0) =
            adapter_spec.edm_connection_handshake_addr;
        this->downstream_edm_worker_location_info_addresses.at(inbound_vc_idx).at(0) =
            adapter_spec.edm_worker_location_info_addr;
        this->downstream_edm_buffer_index_semaphore_addresses.at(inbound_vc_idx).at(0) =
            adapter_spec.buffer_index_semaphore_id;
    }

    // The router keeps one downstream buffer count per VC (router_downstream.hpp, DownstreamTraits::num_slots): every
    // sender channel this VC forwards into must have the same number of buffers.
    const size_t vc_num_buffers = this->downstream_sender_channels_num_buffers.at(inbound_vc_idx);
    TT_FATAL(
        vc_num_buffers == 0 || vc_num_buffers == adapter_spec.num_buffers_per_channel,
        "VC{} forwards into downstream sender channels of {} and {} buffers, but the router keeps one downstream buffer "
        "count per VC: every forwarding channel of a VC must have the same number of buffers",
        inbound_vc_idx,
        vc_num_buffers,
        adapter_spec.num_buffers_per_channel);
    this->downstream_sender_channels_num_buffers.at(inbound_vc_idx) = adapter_spec.num_buffers_per_channel;
    this->downstream_edms_connected_by_vc_set.insert(inbound_vc_idx);
}

uint32_t StaticSizedChannelConnectionWriterAdapter::get_packed_downstream_sender_channel_ids(uint32_t vc_idx) const {
    static_assert(
        builder_config::num_downstream_edms_2d_vc1_wide <= 4,
        "Packed downstream sender-channel IDs reserve four 2D direction slots");
    constexpr uint32_t sender_channel_id_width_bits = 4;
    uint32_t packed_sender_channel_ids = 0;
    const uint32_t mask = this->downstream_edms_connected_by_vc_mask.at(vc_idx);
    for (size_t compact_idx = 0; compact_idx < builder_config::num_downstream_edms_2d_vc1_wide; compact_idx++) {
        if ((mask & (1 << compact_idx)) == 0) {
            continue;
        }
        const auto sender_channel_id = this->downstream_sender_channel_ids.at(vc_idx).at(compact_idx);
        TT_FATAL(sender_channel_id.has_value(), "Missing downstream sender channel for compact slot {}", compact_idx);
        TT_FATAL(
            *sender_channel_id < sizeof(uint16_t) * 8,
            "Downstream sender channel {} exceeds the channel trimming bitfield",
            *sender_channel_id);
        packed_sender_channel_ids |= static_cast<uint32_t>(*sender_channel_id)
                                     << (compact_idx * sender_channel_id_width_bits);
    }
    return packed_sender_channel_ids;
}

uint32_t StaticSizedChannelConnectionWriterAdapter::get_packed_downstream_sender_fabric_positions(
    uint32_t vc_idx, uint32_t vc_fabric_position_start) const {
    constexpr size_t num_2d_entries = builder_config::num_downstream_edms_2d_vc1_wide;
    static_assert(
        num_2d_entries * downstream_sender_position_bits <= 32,
        "Packed downstream sender positions must fit in one word");
    static_assert(
        builder_config::num_max_sender_channels <= (1u << downstream_sender_position_bits),
        "A fabric sender position must fit in a packed field");

    const size_t num_entries = this->is_2D_routing ? num_2d_entries : 1;
    const uint32_t mask = this->downstream_edms_connected_by_vc_mask.at(vc_idx);
    uint32_t packed_positions = 0;
    for (size_t entry = 0; entry < num_entries; entry++) {
        uint32_t vc_relative_channel = 0;
        if ((mask & (1u << entry)) != 0) {
            const auto connected_channel = this->downstream_sender_vc_relative_channel_ids.at(vc_idx).at(entry);
            TT_FATAL(connected_channel.has_value(), "Missing downstream sender channel for downstream entry {}", entry);
            vc_relative_channel = static_cast<uint32_t>(*connected_channel);
        } else {
            // No downstream router here: the router never forwards to this entry, but its kernel still names a
            // register for it at compile time. Give it the channel the direction ranking assigns.
            const auto downstream_direction = this->is_2D_routing
                                                  ? builder::direction_from_compact_index(this->my_direction, entry)
                                                  : this->my_direction;
            vc_relative_channel = builder::get_downstream_sender_channel_for_vc(
                this->is_2D_routing, vc_idx, this->my_direction, downstream_direction);
        }
        const uint32_t position = vc_fabric_position_start + vc_relative_channel;
        TT_FATAL(
            position < (1u << downstream_sender_position_bits),
            "Downstream sender position {} (VC{} base {} + channel {}) does not fit in {} bits",
            position,
            vc_idx,
            vc_fabric_position_start,
            vc_relative_channel,
            downstream_sender_position_bits);
        packed_positions |= position << (entry * downstream_sender_position_bits);
    }
    return packed_positions;
}

void StaticSizedChannelConnectionWriterAdapter::add_local_tensix_connection(
    const SenderWorkerAdapterSpec& adapter_spec, eth_chan_directions /*tensix_direction*/, tt::tt_metal::CoreCoord tensix_noc_xy) {
    this->relay_connection_info.noc_xy = tensix_noc_xy;
    this->relay_connection_info.buffer_base_address = adapter_spec.edm_buffer_base_addr;
    this->relay_connection_info.worker_registration_address = adapter_spec.edm_connection_handshake_addr;
    this->relay_connection_info.worker_location_info_address = adapter_spec.edm_worker_location_info_addr;

    // Get relay-specific info from the builder context
    const auto& tensix_config = builder_context_.get_tensix_config();

    // Store free slots stream ID
    constexpr uint32_t relay_channel_id = static_cast<uint32_t>(UdmRelayChannelId::ROUTER_CHANNEL);
    this->relay_connection_info.free_slots_stream_id =
        tensix_config.get_channel_credits_stream_id(relay_channel_id, FabricTensixCoreType::RELAY);

    this->relay_connection_info.is_connected = true;
}

void StaticSizedChannelConnectionWriterAdapter::fill_downstream_block(
    uint32_t vc_idx, RouterDownstreamBlockValues& block) const {
    // IMPORTANT: All connections on the same VC share the same downstream buffer address.
    // This is a fundamental constraint of the fabric architecture:
    // - For ordinary mesh turns: each sender channel connects to one downstream router
    // - For the from-boundary fanout: multiple sender channels (one per direction) each connect to
    //   one downstream router
    // - All connections on a VC write to the same receiver channel buffer on their respective targets
    //
    // Because of this constraint, one buffer address per downstream entry is sufficient for all connections,
    // including multi-target scenarios.
    //
    // For 1D: single downstream connection (only VC0 supported), at compact index 0.
    TT_FATAL(is_2D_routing || vc_idx == 0, "VC{} is not supported for 1D routing", vc_idx);

    // Connection mask (bit mask indicating which compact indices are valid)
    block.mask = this->downstream_edms_connected_by_vc_mask.at(vc_idx);

    // Dense pack NOC X and Y (methods get mask internally)
    block.noc_x = this->pack_downstream_noc_x_rt_arg(vc_idx);
    block.noc_y = this->pack_downstream_noc_y_rt_arg(vc_idx);

    // Dense pack: iterate through mask bits and fill only valid compact indices (up to four in 2D, one in 1D).
    // For example, if mask=0x5 (binary 101), we fill compact indices 0 and 2 into positions 0 and 1.
    // Per entry: buffer base address, worker registration address, worker location info address and producer-cursor
    // block (packed without stream registers only).
    const size_t num_entries = is_2D_routing ? builder_config::num_downstream_edms_2d_vc1_wide : 1;
    size_t dense = 0;
    for (size_t compact_idx = 0; compact_idx < num_entries; compact_idx++) {
        if ((block.mask & (1u << compact_idx)) == 0) {
            continue;
        }
        block.first_slot_addrs.at(dense) =
            static_cast<uint32_t>(this->downstream_edm_buffer_base_addresses[vc_idx][compact_idx].value_or(0));
        block.registration.at(dense) = static_cast<uint32_t>(
            this->downstream_edm_worker_registration_addresses[vc_idx][compact_idx].value_or(0));
        block.location_info.at(dense) = static_cast<uint32_t>(
            this->downstream_edm_worker_location_info_addresses[vc_idx][compact_idx].value_or(0));
        block.producer_cursors.at(dense) = static_cast<uint32_t>(
            this->downstream_edm_buffer_index_semaphore_addresses[vc_idx][compact_idx].value_or(0));
        dense++;
    }
}

void StaticSizedChannelConnectionWriterAdapter::fill_relay_block(RouterRelay& relay) const {
    // Local tensix (relay) connection info. The walk packs this block only on UDM routers (the router reads it only in
    // UDM mode); other routers get no relay words. A UDM router with no relay connected (a dispatch link's) leaves
    // present = 0, and the walk then packs only that word.
    relay = {};
    if (!this->relay_connection_info.is_connected) {
        return;
    }
    // has_local_tensix_relay_connection = true
    relay.present = 1;
    // relay_buffer_base_addr
    relay.first_slot_addr = static_cast<uint32_t>(this->relay_connection_info.buffer_base_address);
    // relay_noc_x
    relay.noc_x = static_cast<uint32_t>(this->relay_connection_info.noc_xy.x);
    // relay_noc_y
    relay.noc_y = static_cast<uint32_t>(this->relay_connection_info.noc_xy.y);
    // relay_connection_handshake_addr
    relay.registration = static_cast<uint32_t>(this->relay_connection_info.worker_registration_address);
    // relay_worker_location_info_addr
    relay.location_info = static_cast<uint32_t>(this->relay_connection_info.worker_location_info_address);
    // relay_free_slots_stream_id
    relay.free_slots_stream = static_cast<uint32_t>(this->relay_connection_info.free_slots_stream_id);
    // relay_connection_buffer_index_id (queried from fabric context)
    relay.teardown_word = static_cast<uint32_t>(
        builder_context_.get_fabric_router_config().tensix_relay_connection_buffer_index_id);
}

uint32_t StaticSizedChannelConnectionWriterAdapter::pack_downstream_noc_y_rt_arg(uint32_t vc_idx) const {
    if (!is_2D_routing) {
        // 1D routing: single downstream connection
        if (downstream_edms_connected_by_vc[vc_idx].empty()) {
            return 0;
        }
        return downstream_edms_connected_by_vc[vc_idx].front().second.y;
    }

    // 2D routing: dense pack based on mask (get mask internally)
    // CRITICAL: Must iterate through compact_idx in order, not push_back order,
    // to match the order used when packing addresses!
    uint32_t mask = this->downstream_edms_connected_by_vc_mask.at(vc_idx);
    uint32_t noc_y_packed = 0;
    uint32_t dense_idx = 0;

    // Iterate through compact indices in order to match address packing order
    for (size_t compact_idx = 0; compact_idx < builder_config::num_downstream_edms_2d_vc1_wide; compact_idx++) {
        if (mask & (1 << compact_idx)) {
            // Find the connection with this compact_idx
            for (const auto& [direction, noc_xy] : downstream_edms_connected_by_vc[vc_idx]) {
                size_t conn_compact_idx = get_receiver_channel_compact_index(my_direction, direction);
                if (conn_compact_idx == compact_idx) {
                    noc_y_packed |= (noc_xy.y << (dense_idx * 8));
                    dense_idx++;
                    break;
                }
            }
        }
    }
    return noc_y_packed;
}

uint32_t StaticSizedChannelConnectionWriterAdapter::pack_downstream_noc_x_rt_arg(uint32_t vc_idx) const {
    if (!is_2D_routing) {
        // 1D routing: single downstream connection
        if (downstream_edms_connected_by_vc[vc_idx].empty()) {
            return 0;
        }
        return downstream_edms_connected_by_vc[vc_idx].front().second.x;
    }

    // 2D routing: dense pack based on mask (get mask internally)
    // CRITICAL: Must iterate through compact_idx in order, not push_back order,
    // to match the order used when packing addresses!
    uint32_t mask = this->downstream_edms_connected_by_vc_mask.at(vc_idx);
    uint32_t noc_x_packed = 0;
    uint32_t dense_idx = 0;

    // Iterate through compact indices in order to match address packing order
    for (size_t compact_idx = 0; compact_idx < builder_config::num_downstream_edms_2d_vc1_wide; compact_idx++) {
        if (mask & (1 << compact_idx)) {
            // Find the connection with this compact_idx
            for (const auto& [direction, noc_xy] : downstream_edms_connected_by_vc[vc_idx]) {
                size_t conn_compact_idx = get_receiver_channel_compact_index(my_direction, direction);
                if (conn_compact_idx == compact_idx) {
                    noc_x_packed |= (noc_xy.x << (dense_idx * 8));
                    dense_idx++;
                    break;
                }
            }
        }
    }
    return noc_x_packed;
}
/*
 * For 2D fabric, downstream noc x/y coords are packed into uint32_t, one per byte
 * X and Y have separate uint32s
 */
uint32_t StaticSizedChannelConnectionWriterAdapter::encode_noc_ord_for_2d(
    const std::array<std::vector<std::pair<eth_chan_directions, tt::tt_metal::CoreCoord>>, builder_config::num_max_receiver_channels>&
        downstream_edms_connected_by_vc,
    uint32_t vc_idx,
    const std::function<uint32_t(tt::tt_metal::CoreCoord)>& get_noc_ord) const {
    if (!is_2D_routing) {
        // 1D routing: single downstream connection
        if (downstream_edms_connected_by_vc[vc_idx].empty()) {
            return 0;  // no connection here
        }
        TT_FATAL(
            downstream_edms_connected_by_vc[vc_idx].size() == 1,
            "Downstream edms connected by vc should be 1 for non-2D routing. vc_idx: {}, size: {}",
            vc_idx,
            downstream_edms_connected_by_vc[vc_idx].size());
        auto ord = get_noc_ord(downstream_edms_connected_by_vc[vc_idx].front().second);
        return ord;
    }  // 2D routing: encode NOC coordinates using compact index (works for both VC0 and VC1)
    uint32_t ord = 0;
    for (const auto& [direction, noc_xy] : downstream_edms_connected_by_vc[vc_idx]) {
        // Calculate compact index based on direction relative to my_direction
        size_t compact_index = get_receiver_channel_compact_index(my_direction, direction);
        ord |= (get_noc_ord(noc_xy) << (compact_index * 8));
    }
    return ord;
}

void StaticSizedChannelConnectionWriterAdapter::emit_ct_args(
    std::unordered_map<std::string, uint32_t>& named_args) const {
    // One per VC, up to MAX_NUM_RECEIVER_CHANNELS: the kernel reads them all (DOWNSTREAM_SENDER_NUM_BUFFERS_ARRAY)
    for (size_t vc_idx = 0; vc_idx < builder_config::num_max_receiver_channels; vc_idx++) {
        named_args[fmt::format("VC{}_DOWNSTREAM_SENDER_NUM_BUFFERS", vc_idx)] =
            static_cast<uint32_t>(this->downstream_sender_channels_num_buffers[vc_idx]);
    }

    // Validate that all connected VCs have non-zero buffer counts
    // downstream_sender_channels_num_buffers is indexed by VC (receiver channel), not by sender channel
    for (size_t vc_idx = 0; vc_idx < builder_config::num_max_receiver_channels; vc_idx++) {
        if (this->downstream_edms_connected_by_vc_set.contains(vc_idx)) {
            TT_FATAL(
                this->downstream_sender_channels_num_buffers[vc_idx] != 0,
                "Downstream sender channels num buffers must be greater than 0 for vc_idx: {}",
                vc_idx);
        }
    }
}

}  // namespace tt::tt_fabric
