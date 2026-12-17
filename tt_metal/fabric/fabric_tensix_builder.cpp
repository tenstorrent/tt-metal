// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fabric_tensix_builder.hpp"
#include "fabric_tensix_builder_impl.hpp"

#include <tt_stl/assert.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-logger/tt-logger.hpp>

#include "tt_metal/llrt/hal.hpp"
#include "fabric_context.hpp"
#include "fabric_builder_context.hpp"
#include "fabric_host_utils.hpp"
#include "impl/device/device_impl.hpp"
#include "dispatch/kernel_config/relay_mux.hpp"
#include <bit>
#include <algorithm>
#include <utility>

namespace tt::tt_fabric {

namespace {
bool device_has_dispatch_tunnel(const tt::Cluster& cluster, ChipId device_id) {
    auto mmio_device_id = cluster.get_associated_mmio_device(device_id);
    const auto& tunnels_from_mmio = cluster.get_devices_controlled_by_mmio_device(mmio_device_id);
    // results are inclusive of the mmio_device_id so they will never be zero
    TT_FATAL(!tunnels_from_mmio.empty(), "must have at least one mmio device");
    return (tunnels_from_mmio.size() - 1) > 0;
}

}  // namespace

// FabricTensixDatamoverConfig implementation

void FabricTensixDatamoverConfig::find_min_max_eth_channels(const std::vector<tt_metal::Device*>& all_active_devices) {
    min_eth_channels_ = SIZE_MAX;
    max_eth_channels_ = 0;
    num_non_dispatch_routing_planes_ = 0;

    auto device_id = all_active_devices.front()->id();
    const auto& control_plane = fabric_context_.get_control_plane();
    const auto& cluster = fabric_context_.get_cluster();
    bool is_galaxy_cluster = cluster.is_galaxy_cluster();
    has_dispatch_tunnel_ = device_has_dispatch_tunnel(cluster, device_id);

    for (const auto& device : all_active_devices) {
        std::unordered_map<RoutingDirection, std::vector<chan_id_t>> active_fabric_eth_channels;
        std::unordered_map<RoutingDirection, FabricNodeId> chip_neighbors;

        auto fabric_node_id = control_plane.get_fabric_node_id_from_physical_chip_id(device->id());

        for (const auto& direction : tt::tt_fabric::FabricContext::routing_directions) {
            auto active_eth_chans =
                control_plane.get_active_fabric_eth_routing_planes_in_direction(fabric_node_id, direction);
            if (active_eth_chans.empty()) {
                continue;
            }
            auto neighbors = control_plane.get_chip_neighbors(fabric_node_id, direction);

            // assume same neighbor per direction
            TT_FATAL(neighbors.size() == 1, "Multiple neighbor meshes per direction is unsupported");
            TT_FATAL(
                std::set<ChipId>(neighbors.begin()->second.begin(), neighbors.begin()->second.end()).size() == 1,
                "Multiple neighbors per direction is currently unsupported");

            FabricNodeId neighbor_fabric_node_id = FabricNodeId(neighbors.begin()->first, neighbors.begin()->second[0]);
            chip_neighbors.emplace(direction, neighbor_fabric_node_id);

            active_fabric_eth_channels.insert({direction, active_eth_chans});
        }

        size_t total_active_channels = 0;
        for (const auto& [direction, eth_chans] : active_fabric_eth_channels) {
            total_active_channels += eth_chans.size();
        }

        std::vector<chan_id_t> non_dispatch_active_channels;
        non_dispatch_active_channels.reserve(total_active_channels);
        std::set<routing_plane_id_t> non_dispatch_routing_planes;
        for (const auto& [direction, remote_fabric_node_id] : chip_neighbors) {
            dispatch_link_idx_ = tt_metal::RelayMux::get_dispatch_link_index(
                control_plane, is_galaxy_cluster, fabric_node_id, remote_fabric_node_id, device);

            for (const auto& eth_chan : active_fabric_eth_channels[direction]) {
                auto link_idx = control_plane.get_routing_plane_id(fabric_node_id, eth_chan);

                if (!(has_dispatch_tunnel_ && link_idx == dispatch_link_idx_)) {
                    non_dispatch_active_channels.push_back(eth_chan);
                    non_dispatch_routing_planes.insert(link_idx);
                }
            }
        }

        // Update both min and max in a single pass
        size_t channel_count = non_dispatch_active_channels.size();
        max_eth_channels_ = std::max(max_eth_channels_, channel_count);
        min_eth_channels_ = std::min(min_eth_channels_, channel_count);

        // Track number of unique non-dispatch routing planes
        // Should be the same across all devices, so just take the max
        num_non_dispatch_routing_planes_ =
            std::max(num_non_dispatch_routing_planes_, non_dispatch_routing_planes.size());
    }

    // If no channels found, set min to 0
    if (min_eth_channels_ == SIZE_MAX) {
        min_eth_channels_ = 0;
    }
}

void FabricTensixDatamoverConfig::build_per_device_channel_mappings(
    const std::vector<tt_metal::Device*>& all_active_devices) {
    const auto& control_plane = fabric_context_.get_control_plane();

    // Create per-device channel mappings using real ethernet channel IDs
    for (const auto& device : all_active_devices) {
        auto dev_id = device->id();
        auto fabric_node_id = control_plane.get_fabric_node_id_from_physical_chip_id(dev_id);
        // Get all active ethernet channels for this device
        auto active_channels = control_plane.get_active_fabric_eth_channels(fabric_node_id);

        // Initialize per-device mappings
        eth_chan_to_core_index_[dev_id] = std::unordered_map<size_t, size_t>();
        eth_chan_to_core_id_[dev_id] = std::unordered_map<size_t, FabricTensixCoreType>();

        // Create round-robin mapping using the actual ethernet channel IDs from active_channels
        // Skip dispatch link channels - they don't get tensix builders
        size_t channel_index = 0;
        for (auto [eth_chan_id, eth_chan_dir] : active_channels) {
            routing_plane_id_t routing_plane_id = control_plane.get_routing_plane_id(fabric_node_id, eth_chan_id);
            eth_chan_to_core_index_[dev_id][eth_chan_id] = channel_index;
            eth_chan_to_core_id_[dev_id][eth_chan_id] = FabricTensixCoreType::MUX;

            if (!(has_dispatch_tunnel_ && routing_plane_id == dispatch_link_idx_)) {
                channel_index++;
            }
        }
    }
}

FabricTensixDatamoverConfig::FabricTensixDatamoverConfig(
    const FabricContext& fabric_context, const FabricTensixSessionInputs& inputs) :
    fabric_context_(fabric_context) {
    // Initialize channel mappings and configurations, skipping the rest initialization if there are no ethernet found
    if (!initialize_channel_mappings(inputs)) {
        return;
    }
    calculate_buffer_allocations();
    create_configs();  // Mode-aware config creation
}

bool FabricTensixDatamoverConfig::initialize_channel_mappings(const FabricTensixSessionInputs& inputs) {
    const bool is_TG = (fabric_context_.get_cluster().get_cluster_type() == tt_metal::ClusterType::TG);
    TT_FATAL(!is_TG, "Fabric with tensix extension is not supported for TG");

    const auto& all_active_devices = inputs.active_devices;
    TT_FATAL(!all_active_devices.empty(), "No active devices found in DeviceManager");

    // Calculate and cache min/max ethernet channels once for later use
    find_min_max_eth_channels(all_active_devices);

    auto* device = all_active_devices.front();
    auto device_id = device->id();

    logical_fabric_mux_cores_ = inputs.logical_fabric_mux_cores;
    // TODO: once we merge the mux cores from dispatch to fabric, we can remove this.
    logical_dispatch_mux_cores_ = inputs.logical_dispatch_mux_cores;

    TT_FATAL(!logical_fabric_mux_cores_.empty(), "No logical fabric mux cores found for device {}", device_id);

    // Initialize translated mux cores (coordinates should be same across devices)
    for (const auto& logical_core : logical_fabric_mux_cores_) {
        tt::tt_metal::CoreCoord translated_core = device->worker_core_from_logical_core(logical_core);
        translated_fabric_or_dispatch_mux_cores_.insert(translated_core);
        translated_fabric_mux_cores_.insert(translated_core);
    }
    for (const auto& logical_core : logical_dispatch_mux_cores_) {
        tt::tt_metal::CoreCoord translated_core = device->worker_core_from_logical_core(logical_core);
        translated_fabric_or_dispatch_mux_cores_.insert(translated_core);
        translated_dispatch_mux_cores_.insert(translated_core);
    }

    // Check if we found any active ethernet channels
    if (max_eth_channels_ == 0) {
        log_warning(tt::LogMetal, "No active ethernet channels found in the system");
        return false;
    }

    TT_FATAL(!logical_fabric_mux_cores_.empty(), "logical_fabric_mux_cores_ is empty before division");

    // Calculate number of configs per core (should always be 1: one eth channel per core)
    num_configs_per_core_ =
        (max_eth_channels_ + logical_fabric_mux_cores_.size() - 1) / logical_fabric_mux_cores_.size();
    TT_FATAL(
        num_configs_per_core_ == 1,
        "Expected 1 config per core (one eth channel per core), but got {} configs per core",
        num_configs_per_core_);

    // One core type (the mux, on BRISC) per tensix core
    num_used_riscs_per_tensix_ =
        fabric_context_.get_fabric_tensix_config() == tt::tt_fabric::FabricTensixConfig::MUX ? 1 : 0;

    // Second pass: create per-device channel mappings
    build_per_device_channel_mappings(all_active_devices);

    return true;
}

// The mux's channel counts: the topology's router channels and one worker channel
std::map<ChannelTypes, uint32_t> FabricTensixDatamoverConfig::calculate_mux_channel_counts() const {
    std::map<ChannelTypes, uint32_t> channel_counts;
    // Router channel count: 1 for 1D topologies, 3 for 2D topologies
    channel_counts[ChannelTypes::ROUTER_CHANNEL] =
        builder_config::get_vc0_downstream_edm_count(fabric_context_.is_2D_routing_enabled());
    channel_counts[ChannelTypes::WORKER_CHANNEL] = 1;
    return channel_counts;
}

void FabricTensixDatamoverConfig::calculate_buffer_allocations() {
    const auto& hal = fabric_context_.get_hal();

    // Guard against division by zero
    TT_FATAL(
        num_used_riscs_per_tensix_ > 0,
        "num_used_riscs_per_tensix_ must be greater than 0, but got {}",
        num_used_riscs_per_tensix_);

    // Get buffer size from fabric context
    buffer_size_bytes_full_size_channel_ =
        fabric_context_.get_fabric_packet_header_size_bytes() + fabric_context_.get_fabric_max_payload_size_bytes();

    // Calculate available L1 space for tensix cores
    uint32_t l1_base =
        hal.get_dev_addr(tt_metal::HalProgrammableCoreType::TENSIX, tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED);
    uint32_t l1_size =
        hal.get_dev_size(tt_metal::HalProgrammableCoreType::TENSIX, tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED);

    // Get L1 alignment requirement
    size_t l1_alignment = hal.get_alignment(tt_metal::HalMemType::L1);

    // Reserve space for both core types with proper alignment
    space_per_risc_ = l1_size / num_used_riscs_per_tensix_;
    space_per_risc_ = (space_per_risc_ / l1_alignment) * l1_alignment;  // Align down to L1 alignment

    mux_channel_counts_ = calculate_mux_channel_counts();

    // Calculate total number of mux channels
    num_channels_for_mux_ = 0;
    for (const auto& [type, count] : mux_channel_counts_) {
        num_channels_for_mux_ += count;
    }

    // Calculate buffers per channel based on available space and max channels
    size_t space_needed_for_max_channels = num_channels_for_mux_ * buffer_size_bytes_full_size_channel_;

    size_t number_of_buffers_per_channel = std::bit_floor(space_per_risc_ / space_needed_for_max_channels);
    TT_FATAL(number_of_buffers_per_channel > 0, "number of buffers per channel must be non-zero");

    // To prevent overflow of num_buffers_per_channel_ (which is uint8_t), we max number of buffers per channel to 128
    if (number_of_buffers_per_channel >= std::numeric_limits<uint8_t>::max()) {
        log_warning(
            tt::LogMetal, "Number of buffers per channel overflows uint8_t, setting to 128 to prevent byte overflow");
        num_buffers_per_channel_ = 128;
    } else {
        num_buffers_per_channel_ = static_cast<uint8_t>(number_of_buffers_per_channel);
    }

    // Build buffer counts map for each mux channel type (all use same buffer count for now)
    for (const auto& [type, channel_count] : mux_channel_counts_) {
        mux_channel_buffer_counts_[type] = num_buffers_per_channel_;
    }

    // Set base addresses for each core type with proper L1 alignment
    for (size_t i = 0; i < num_used_riscs_per_tensix_; ++i) {
        FabricTensixCoreType core_id = static_cast<FabricTensixCoreType>(i);
        base_l1_addresses_[core_id] = l1_base + (i * space_per_risc_);
    }
}

std::shared_ptr<FabricTensixDatamoverMuxConfig> FabricTensixDatamoverConfig::create_mux_config(
    FabricTensixCoreType core_id) {
    // Calculate the end address for this core's allocated L1 space
    size_t l1_end_address = base_l1_addresses_[core_id] + space_per_risc_;

    std::map<ChannelTypes, ChannelTypeConfig> channel_type_configs;
    for (const auto& [type, count] : mux_channel_counts_) {
        uint32_t num_buffers = mux_channel_buffer_counts_[type];
        channel_type_configs[type] = ChannelTypeConfig(count, num_buffers, buffer_size_bytes_full_size_channel_);
    }

    return std::make_shared<FabricTensixDatamoverMuxConfig>(
        fabric_context_,
        *this,
        channel_type_configs,         // channel_type_configs map (already sorted)
        base_l1_addresses_[core_id],  // base_l1_address
        l1_end_address                // l1_end_address
    );
}

void FabricTensixDatamoverConfig::create_configs() {
    if (fabric_context_.get_fabric_tensix_config() == tt::tt_fabric::FabricTensixConfig::MUX) {
        configs_[FabricTensixCoreType::MUX] = create_mux_config(FabricTensixCoreType::MUX);
    }
}

// Getter implementations
size_t FabricTensixDatamoverConfig::get_base_l1_address(FabricTensixCoreType core_id) const {
    auto it = base_l1_addresses_.find(core_id);
    TT_FATAL(it != base_l1_addresses_.end(), "Base L1 address not found for core type {}", static_cast<int>(core_id));
    return it->second;
}

std::pair<uint32_t, uint32_t> FabricTensixDatamoverConfig::get_noc_xy(
    tt_metal::IDevice* device, uint32_t eth_chan_id) const {
    tt::tt_metal::CoreCoord core = get_core_for_channel(device->id(), eth_chan_id);
    tt::tt_metal::CoreCoord physical_core = device->worker_core_from_logical_core(core);
    return {physical_core.x, physical_core.y};
}

size_t FabricTensixDatamoverConfig::get_channels_base_address(
    FabricTensixCoreType core_id, size_t tensix_channel_id) const {
    TT_FATAL(
        core_id == FabricTensixCoreType::MUX,
        "caller must be for accessing mux config, but was accessing: {} config",
        core_id);
    auto config = get_config(core_id);
    return config->get_channel_base_address(tt::tt_fabric::ChannelTypes::WORKER_CHANNEL, tensix_channel_id);
}

FabricTensixCoreType FabricTensixDatamoverConfig::get_core_id_for_channel(
    ChipId device_id, uint32_t eth_chan_id) const {
    auto device_it = eth_chan_to_core_id_.find(device_id);
    TT_FATAL(device_it != eth_chan_to_core_id_.end(), "Device {} not found in core type mapping", device_id);

    auto it = device_it->second.find(eth_chan_id);
    TT_FATAL(
        it != device_it->second.end(),
        "Core type not found for ethernet channel {} on device {}",
        eth_chan_id,
        device_id);
    return it->second;
}

tt::tt_metal::CoreCoord FabricTensixDatamoverConfig::get_core_for_channel(ChipId device_id, uint32_t eth_chan_id) const {
    auto device_it = eth_chan_to_core_index_.find(device_id);
    TT_FATAL(device_it != eth_chan_to_core_index_.end(), "Device {} not found in core mapping", device_id);

    auto it = device_it->second.find(eth_chan_id);
    TT_FATAL(
        it != device_it->second.end(),
        "Core index not found for ethernet channel {} on device {}",
        eth_chan_id,
        device_id);

    size_t core_index = it->second;
    TT_FATAL(core_index < logical_fabric_mux_cores_.size(), "Invalid core index {}", core_index);
    return logical_fabric_mux_cores_[core_index];
}

std::shared_ptr<FabricTensixDatamoverBaseConfig> FabricTensixDatamoverConfig::get_config(
    FabricTensixCoreType core_id) const {
    auto it = configs_.find(core_id);
    TT_FATAL(it != configs_.end(), "Config not found for core type {}", static_cast<int>(core_id));
    return it->second;
}

bool FabricTensixDatamoverConfig::is_core_id_active(FabricTensixCoreType core_id) const {
    return configs_.contains(core_id);
}

size_t FabricTensixDatamoverConfig::get_local_flow_control_semaphore_address(
    uint32_t channel_id, FabricTensixCoreType core_id) const {
    TT_FATAL(
        core_id == FabricTensixCoreType::MUX,
        "caller must be for accessing mux config, but was accessing: {} config",
        core_id);
    auto config = get_config(core_id);
    auto channel_type = tt::tt_fabric::ChannelTypes::WORKER_CHANNEL;
    return config->get_flow_control_address(channel_type, channel_id);
}

size_t FabricTensixDatamoverConfig::get_connection_semaphore_address(
    uint32_t channel_id, FabricTensixCoreType core_id) const {
    TT_FATAL(
        core_id == FabricTensixCoreType::MUX,
        "caller must be for accessing mux config, but was accessing: {} config",
        core_id);
    auto config = get_config(core_id);
    auto channel_type = tt::tt_fabric::ChannelTypes::WORKER_CHANNEL;
    return config->get_connection_handshake_address(channel_type, channel_id);
}

size_t FabricTensixDatamoverConfig::get_worker_conn_info_base_address(
    uint32_t channel_id, FabricTensixCoreType core_id) const {
    TT_FATAL(
        core_id == FabricTensixCoreType::MUX,
        "caller must be for accessing mux config, but was accessing: {} config",
        core_id);
    auto config = get_config(core_id);
    auto channel_type = tt::tt_fabric::ChannelTypes::WORKER_CHANNEL;
    return config->get_connection_info_address(channel_type, channel_id);
}

size_t FabricTensixDatamoverConfig::get_buffer_index_semaphore_address(
    uint32_t channel_id, FabricTensixCoreType core_id) const {
    TT_FATAL(
        core_id == FabricTensixCoreType::MUX,
        "caller must be for accessing mux config, but was accessing: {} config",
        core_id);
    auto config = get_config(core_id);
    auto channel_type = tt::tt_fabric::ChannelTypes::WORKER_CHANNEL;
    return config->get_buffer_index_address(channel_type, channel_id);
}

size_t FabricTensixDatamoverConfig::get_channel_credits_stream_id(
    uint32_t channel_id, FabricTensixCoreType core_id) const {
    auto config = get_config(core_id);
    tt::tt_fabric::ChannelTypes channel_type;
    if (core_id == FabricTensixCoreType::MUX) {
        channel_type = tt::tt_fabric::ChannelTypes::WORKER_CHANNEL;
    } else {
        channel_type = tt::tt_fabric::ChannelTypes::ROUTER_CHANNEL;
    }
    size_t stream_id = config->get_channel_credits_stream_id(channel_type, channel_id);
    return stream_id;
}

std::pair<uint32_t, uint32_t> FabricTensixDatamoverConfig::get_termination_address_and_signal(
    FabricTensixCoreType core_id) const {
    TT_FATAL(
        is_core_id_active(core_id), "Core type {} is not active in fabric tensix config", static_cast<int>(core_id));

    auto config = get_config(core_id);
    return std::make_pair(
        config->get_termination_signal_address(), tt::tt_fabric::TerminationSignal::IMMEDIATELY_TERMINATE);
}

// FabricTensixDatamoverBuilder implementation

FabricTensixDatamoverBuilder::FabricTensixDatamoverBuilder(
    std::unique_ptr<FabricTensixDatamoverMuxBuilder> mux_builder,
    const tt::tt_metal::CoreCoord& logical_core,
    tt::tt_fabric::FabricNodeId local_fabric_node_id,
    tt::tt_fabric::FabricNodeId remote_fabric_node_id,
    uint32_t noc_x,
    uint32_t noc_y,
    eth_chan_directions direction) :
    FabricDatamoverBuilderBase(noc_x, noc_y, direction),
    mux_builder_(std::move(mux_builder)),
    logical_core_(logical_core),
    local_fabric_node_id_(local_fabric_node_id),
    remote_fabric_node_id_(remote_fabric_node_id) {
    TT_FATAL(mux_builder_ != nullptr, "Mux builder cannot be null");
}

FabricTensixDatamoverBuilder FabricTensixDatamoverBuilder::build(
    const FabricContext& fabric_context,
    tt_metal::IDevice* device,
    tt_metal::Program& /*program*/,
    tt::tt_fabric::FabricNodeId local_fabric_node_id,
    tt::tt_fabric::FabricNodeId remote_fabric_node_id,
    uint32_t ethernet_channel_id,
    eth_chan_directions direction,
    std::vector<bool>&& sender_channel_injection_flags) {
    const auto& control_plane = fabric_context.get_control_plane();
    const auto& tensix_config = fabric_context.get_builder_context().get_tensix_config();

    // Get core for this ethernet channel
    tt::tt_metal::CoreCoord my_core_logical = tensix_config.get_core_for_channel(device->id(), ethernet_channel_id);

    // Get NOC coordinates
    auto [noc_x, noc_y] = tensix_config.get_noc_xy(device, ethernet_channel_id);

    // Get link index (routing plane ID) from control plane using channel ID
    uint32_t link_idx = control_plane.get_routing_plane_id(local_fabric_node_id, ethernet_channel_id);

    TT_FATAL(tensix_config.is_core_id_active(FabricTensixCoreType::MUX), "The fabric tensix mux has no config");
    auto mux_config =
        std::dynamic_pointer_cast<FabricTensixDatamoverMuxConfig>(tensix_config.get_config(FabricTensixCoreType::MUX));
    TT_FATAL(mux_config != nullptr, "Expected a mux config for the fabric tensix mux");
    auto mux_builder = std::make_unique<FabricTensixDatamoverMuxBuilder>(
        my_core_logical,
        local_fabric_node_id,
        remote_fabric_node_id,
        ethernet_channel_id,
        link_idx,
        FabricTensixCoreType::MUX,
        noc_x,
        noc_y,
        mux_config,
        direction);

    auto builder = FabricTensixDatamoverBuilder(
        std::move(mux_builder), my_core_logical, local_fabric_node_id, remote_fabric_node_id, noc_x, noc_y, direction);
    builder.set_sender_channel_injection_flags_from_vector(std::move(sender_channel_injection_flags));
    return builder;
}

void FabricTensixDatamoverBuilder::create_and_compile(tt_metal::Program& program) {
    TT_FATAL(mux_builder_ != nullptr, "Mux builder must not be null");
    mux_builder_->create_and_compile(program);
}

tt::tt_fabric::SenderWorkerAdapterSpec FabricTensixDatamoverBuilder::build_connection_to_fabric_channel(
    uint32_t channel_id) const {
    TT_FATAL(mux_builder_ != nullptr, "Mux builder must not be null");
    return mux_builder_->build_connection_to_fabric_channel(channel_id);
}

uint32_t FabricTensixDatamoverBuilder::get_noc_x() const { return FabricDatamoverBuilderBase::get_noc_x(); }

uint32_t FabricTensixDatamoverBuilder::get_noc_y() const { return FabricDatamoverBuilderBase::get_noc_y(); }

eth_chan_directions FabricTensixDatamoverBuilder::get_direction() const {
    return FabricDatamoverBuilderBase::get_direction();
}

void FabricTensixDatamoverBuilder::append_upstream_routers_noc_xy(uint32_t noc_x, uint32_t noc_y) {
    TT_FATAL(mux_builder_ != nullptr, "Mux builder must not be null");
    mux_builder_->append_upstream_routers_noc_xy(noc_x, noc_y);
}

void FabricTensixDatamoverBuilder::set_sender_channel_injection_flags_from_vector(std::vector<bool>&& flags) {
    TT_FATAL(mux_builder_ != nullptr, "Mux builder must not be null");
    // Validate that input vector size matches the number of channels
    uint8_t total_num_channels = mux_builder_->config_->get_total_num_channels();

    TT_FATAL(
        flags.size() == total_num_channels,
        "Internal error: injection flags vector size {} does not match total number of mux channels {}",
        flags.size(),
        total_num_channels);

    // Move flags to mux config (transfers ownership via setter)
    mux_builder_->set_sender_channel_injection_flags(std::move(flags));
}

}  // namespace tt::tt_fabric
