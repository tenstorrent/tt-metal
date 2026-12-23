// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tt_metal/fabric/builder/downstream_ring_sizes.hpp"
#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "tt_metal/fabric/builder/fabric_static_sized_channels_allocator.hpp"
#include "tt_metal/fabric/builder/router_runtime_args.hpp"
#include "tt_metal/hostdevcommon/api/hostdevcommon/fabric_common.h"
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace tt::tt_fabric {

class FabricBuilderContext;

// Local tensix (relay) connection info for UDM mode
struct LocalTensixRelayConnectionInfo {
    tt::tt_metal::CoreCoord noc_xy = {0, 0};
    size_t buffer_base_address = 0;
    size_t worker_registration_address = 0;
    size_t worker_location_info_address = 0;
    size_t free_slots_stream_id = 0;
    bool is_connected = false;
};

struct SenderWorkerAdapterSpec {
    size_t edm_noc_x = 0;
    size_t edm_noc_y = 0;
    size_t edm_buffer_base_addr = 0;
    size_t num_buffers_per_channel = 0;
    size_t edm_l1_sem_addr = 0;
    size_t edm_connection_handshake_addr = 0;
    size_t edm_worker_location_info_addr = 0;  // The EDM's location for `EDMChannelWorkerLocationInfo`
    size_t buffer_size_bytes = 0;
    size_t buffer_index_semaphore_id = 0;  // the semaphore ID on the EDM, not the worker
    eth_chan_directions edm_direction = eth_chan_directions::EAST;
    // The channel's free-slots stream register, where the producer is a router (it takes it at compile time)
    std::optional<uint32_t> free_slots_register = std::nullopt;
};

/*
 * Base class for channel connection writer adapters.
 * These adapters are used during the fabric build phase and hold information about the connection between
 * a producer (i.e. receiver/inbound channel) and its consumer. The adapter is from the producer's
 * perspective; the adapter itself does not perform and write functions.
 *
 * General metadata about the connection is held in the adapter:
 *  - how many downstream routers there are and what their Noc coordinates are
 *  - connection address information
 *    - where to store our noc x/y on the consumer core
 *    - where to signal the consumer core to establish a connection
 *    - etc
 */
class ChannelConnectionWriterAdapter {
public:
    // Adds downstream noc x/y. `sender_channel_idx` is the downstream sender channel's flat index on its router;
    // `sender_channel_vc_relative_idx` is the same channel counted within its VC.
    virtual void add_downstream_connection(
        const SenderWorkerAdapterSpec& adapter_spec,
        uint32_t inbound_vc_idx,
        uint32_t sender_channel_idx,
        uint32_t sender_channel_vc_relative_idx,
        eth_chan_directions downstream_direction,
        tt::tt_metal::CoreCoord downstream_noc_xy,
        bool is_2D_routing) = 0;

    // Fills one VC's downstream block of the router's runtime args.
    virtual void fill_downstream_block(uint32_t vc_idx, RouterDownstreamBlockValues& block) const = 0;
    // Fills the relay block of the router's runtime args (UDM). Not present when no relay is connected.
    virtual void fill_relay_block(RouterRelay& relay) const = 0;
    // Each downstream entry's sender channel slot count, per VC, as DOWNSTREAM_VC{v}_SENDER_NUM_BUFFERS named CT args.
    virtual void emit_ct_args(std::unordered_map<std::string, uint32_t>& named_args) const = 0;

    // Add connection to local tensix (relay in UDM mode)
    virtual void add_local_tensix_connection(const SenderWorkerAdapterSpec&, eth_chan_directions, tt::tt_metal::CoreCoord) = 0;

    // Get the number of downstream EDMs connected for a specific VC
    virtual uint32_t get_downstream_edm_count_for_vc(uint32_t vc_idx) const = 0;

    // Get the connection mask for a specific VC
    virtual uint32_t get_downstream_edm_mask_for_vc(uint32_t vc_idx) const = 0;

    // Pack destination routers' absolute sender channel IDs by compact 2D downstream slot.
    virtual uint32_t get_packed_downstream_sender_channel_ids(uint32_t vc_idx) const = 0;

    // Pack, by downstream entry (the compact 2D downstream slot; entry 0 in 1D), the fabric position of the sender
    // channel this router's traffic takes on that downstream router: `vc_fabric_position_start` (the VC's base in the
    // fabric-wide sender table) plus the channel's index within its VC. Four bits per entry. The router kernel reads
    // its downstream free-slots registers through these (DOWNSTREAM_VC<n>_SENDER_POSITIONS).
    virtual uint32_t get_packed_downstream_sender_fabric_positions(
        uint32_t vc_idx, uint32_t vc_fabric_position_start) const = 0;

    // The free-slots register of the sender channel a downstream entry forwards into; none where the entry has no
    // downstream router (a Tensix mux, or nothing).
    virtual std::optional<uint32_t> get_downstream_free_slots_register(uint32_t vc_idx, size_t entry) const = 0;

    // Every downstream connection of a VC represented as downstream router's (direction, NoC x/y), in the
    // order they were added.
    virtual const std::vector<std::pair<eth_chan_directions, tt::tt_metal::CoreCoord>>& get_downstream_connections(
        uint32_t vc_idx) const = 0;

protected:
    ~ChannelConnectionWriterAdapter() = default;

private:
    std::array<std::optional<size_t>, builder_config::num_max_receiver_channels> downstream_edm_vcs_noc_x = {};
    std::array<std::optional<size_t>, builder_config::num_max_receiver_channels> downstream_edm_vcs_noc_y = {};
    std::array<std::optional<size_t>, builder_config::num_max_receiver_channels>
        downstream_edm_vcs_worker_registration_address = {};
    std::array<std::optional<size_t>, builder_config::num_max_receiver_channels>
        downstream_edm_vcs_worker_location_info_address = {};
};

/*
 * Static-sized channel connection writer adapter to represent a connection to a static-sized
 * downstream sender(outbound) channel.
 */
class StaticSizedChannelConnectionWriterAdapter final : public ChannelConnectionWriterAdapter {
public:
    // builder_context must outlive the adapter.
    StaticSizedChannelConnectionWriterAdapter(
        const FabricBuilderContext& builder_context,
        FabricStaticSizedChannelsAllocator& allocator,
        tt::tt_fabric::Topology topology,
        eth_chan_directions my_direction);

    void add_downstream_connection(
        const SenderWorkerAdapterSpec& adapter_spec,
        uint32_t inbound_vc_idx,
        uint32_t sender_channel_idx,
        uint32_t sender_channel_vc_relative_idx,
        eth_chan_directions downstream_direction,
        tt::tt_metal::CoreCoord downstream_noc_xy,
        bool is_2D_routing) override;

    void add_local_tensix_connection(
        const SenderWorkerAdapterSpec& adapter_spec,
        eth_chan_directions tensix_direction,
        tt::tt_metal::CoreCoord tensix_noc_xy) override;

    void fill_downstream_block(uint32_t vc_idx, RouterDownstreamBlockValues& block) const override;
    void fill_relay_block(RouterRelay& relay) const override;

    uint32_t get_downstream_edms_connected() const;

    // Get the number of downstream EDMs connected for a specific VC
    uint32_t get_downstream_edm_count_for_vc(uint32_t vc_idx) const override {
        return downstream_edms_connected_by_vc.at(vc_idx).size();
    }

    // Get the connection mask for a specific VC
    uint32_t get_downstream_edm_mask_for_vc(uint32_t vc_idx) const override {
        return downstream_edms_connected_by_vc_mask.at(vc_idx);
    }

    uint32_t get_packed_downstream_sender_channel_ids(uint32_t vc_idx) const override;
    uint32_t get_packed_downstream_sender_fabric_positions(
        uint32_t vc_idx, uint32_t vc_fabric_position_start) const override;
    std::optional<uint32_t> get_downstream_free_slots_register(uint32_t vc_idx, size_t entry) const override {
        return downstream_free_slots_registers.at(vc_idx).at(entry);
    }

    const std::vector<std::pair<eth_chan_directions, tt::tt_metal::CoreCoord>>& get_downstream_connections(
        uint32_t vc_idx) const override {
        return downstream_edms_connected_by_vc.at(vc_idx);
    }

private:
    uint32_t pack_downstream_noc_y_rt_arg(uint32_t vc_idx) const;
    uint32_t pack_downstream_noc_x_rt_arg(uint32_t vc_idx) const;
    uint32_t encode_noc_ord_for_2d(
        const std::array<
            std::vector<std::pair<eth_chan_directions, tt::tt_metal::CoreCoord>>,
            builder_config::num_max_receiver_channels>& downstream_edms_connected_by_vc,
        uint32_t vc_idx,
        const std::function<uint32_t(tt::tt_metal::CoreCoord)>& get_noc_ord) const;

    void emit_ct_args(std::unordered_map<std::string, uint32_t>& named_args) const override;

    // holds which downstream cores a given receiver/inbound channel VC can feed into
    std::array<std::vector<std::pair<eth_chan_directions, tt::tt_metal::CoreCoord>>, builder_config::num_max_receiver_channels>
        downstream_edms_connected_by_vc = {};

    // holds the number of buffer slots per downstream sender channel
    std::array<std::optional<size_t>, builder_config::num_max_sender_channels> sender_channels_num_buffers = {};

    // The slots of the downstream sender channel each entry forwards into, per VC.
    DownstreamRingSizes downstream_ring_sizes;

    // For VC0: holds base addresses for up to 3 downstream EDMs (indexed by compact index)
    std::array<
        std::array<std::optional<size_t>, builder_config::max_downstream_edms>,
        builder_config::num_max_receiver_channels>
        downstream_edm_buffer_base_addresses = {};

    // Per-VC connection mask: bitmask indicating which downstream EDMs are connected for each VC
    std::array<uint32_t, builder_config::num_max_receiver_channels> downstream_edms_connected_by_vc_mask = {};

    // Destination router's absolute sender channel for each compact downstream slot.
    std::array<
        std::array<std::optional<size_t>, builder_config::max_downstream_edms>,
        builder_config::num_max_receiver_channels>
        downstream_sender_channel_ids = {};

    // The same channels counted within their VC, for each downstream entry (entry 0 in 1D).
    std::array<
        std::array<std::optional<size_t>, builder_config::max_downstream_edms>,
        builder_config::num_max_receiver_channels>
        downstream_sender_vc_relative_channel_ids = {};
    std::array<
        std::array<std::optional<uint32_t>, builder_config::max_downstream_edms>,
        builder_config::num_max_receiver_channels>
        downstream_free_slots_registers = {};

    std::array<
        std::array<std::optional<size_t>, builder_config::max_downstream_edms>,
        builder_config::num_max_receiver_channels>
        downstream_edm_worker_registration_addresses = {};
    std::array<
        std::array<std::optional<size_t>, builder_config::max_downstream_edms>,
        builder_config::num_max_receiver_channels>
        downstream_edm_worker_location_info_addresses = {};

    const FabricBuilderContext& builder_context_;
    bool is_2D_routing = false;
    eth_chan_directions my_direction = eth_chan_directions::EAST;

    // Local tensix (relay) connection info for UDM mode
    LocalTensixRelayConnectionInfo relay_connection_info;
};


}  // namespace tt::tt_fabric
