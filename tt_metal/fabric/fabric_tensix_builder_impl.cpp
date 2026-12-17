// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fabric_tensix_builder_impl.hpp"

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-logger/tt-logger.hpp>

#include "tt_metal/llrt/hal.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_host_utils.hpp"
#include "tt_metal/fabric/fabric_router_builder.hpp"
#include "tt_metal/fabric/builder/fabric_static_sized_channels_allocator.hpp"
#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include <utility>

namespace tt::tt_fabric {

// ==================================================================================================
// FabricTensixDatamoverBaseConfig Implementation
// ==================================================================================================

// MemoryRegion implementation
FabricTensixDatamoverBaseConfig::MemoryRegion::MemoryRegion(size_t base, size_t unit_sz, size_t count) :
    base_address(base), unit_size(unit_sz), num_units(count) {}

size_t FabricTensixDatamoverBaseConfig::MemoryRegion::get_address(size_t offset) const {
    if (num_units == 0) {
        TT_FATAL(offset == 0, "Offset {} is invalid for empty region (num_units == 0)", offset);
        return base_address;
    }
    TT_FATAL(offset < num_units, "Offset {} exceeds region size {}", offset, num_units);
    return base_address + (offset * unit_size);
}

size_t FabricTensixDatamoverBaseConfig::MemoryRegion::get_end_address() const {
    return base_address + (num_units * unit_size);
}

size_t FabricTensixDatamoverBaseConfig::MemoryRegion::get_total_size() const { return num_units * unit_size; }

// Base Config Constructor
FabricTensixDatamoverBaseConfig::FabricTensixDatamoverBaseConfig(
    const FabricContext& fabric_context,
    const FabricTensixDatamoverConfig& tensix_config,
    const std::map<ChannelTypes, ChannelTypeConfig>& channel_configs,
    size_t base_l1_address,
    size_t l1_end_address) :
    fabric_context_(fabric_context), tensix_config_(tensix_config), channel_configs_(channel_configs) {
    TT_FATAL(!channel_configs_.empty(), "At least one channel type must be configured");

    // Calculate total number of channels across all types (cached as member variable)
    num_total_channels_ = 0;
    for (const auto& [type, config] : channel_configs_) {
        num_total_channels_ += config.num_channels;
    }

    TT_FATAL(num_total_channels_ > 0, "Total number of channels must be greater than 0");

    // Validate buffer sizes
    size_t max_buffer_size_bytes = fabric_context_.get_fabric_channel_buffer_size_bytes();
    for (const auto& [type, config] : channel_configs_) {
        TT_FATAL(
            config.buffer_size_bytes <= max_buffer_size_bytes,
            "Buffer size bytes should be less than or equal to: {}, but got: {}",
            max_buffer_size_bytes,
            config.buffer_size_bytes);
    }

    const auto& hal = fabric_context_.get_hal();
    noc_aligned_address_size_bytes_ = hal.get_alignment(tt::tt_metal::HalMemType::L1);

    // Initialize memory regions sequentially
    size_t current_address = base_l1_address;

    status_region_ = MemoryRegion(current_address, noc_aligned_address_size_bytes_, 1);
    current_address = status_region_.get_end_address();

    local_fabric_router_status_region_ = MemoryRegion(current_address, noc_aligned_address_size_bytes_, 1);
    current_address = local_fabric_router_status_region_.get_end_address();

    termination_signal_region_ = MemoryRegion(current_address, noc_aligned_address_size_bytes_, 1);
    current_address = termination_signal_region_.get_end_address();

    // Allocate per-channel-type regions (organized by ChannelTypes)
    // std::map already maintains sorted order by ChannelTypes enum, no need to sort!
    for (const auto& [type, config] : channel_configs_) {
        // Connection info region: stores EDMChannelWorkerLocationInfo per channel
        connection_info_regions_[type] =
            MemoryRegion(current_address, sizeof(tt::tt_fabric::EDMChannelWorkerLocationInfo), config.num_channels);
        current_address = connection_info_regions_[type].get_end_address();

        // Connection handshake region: liveness/handshake per channel
        connection_handshake_regions_[type] =
            MemoryRegion(current_address, noc_aligned_address_size_bytes_, config.num_channels);
        current_address = connection_handshake_regions_[type].get_end_address();

        // Flow control region: reserved/unused per channel
        flow_control_regions_[type] =
            MemoryRegion(current_address, noc_aligned_address_size_bytes_, config.num_channels);
        current_address = flow_control_regions_[type].get_end_address();

        // Buffer index region: producer cursor handoff per channel. The producer reads and writes
        // each entry as a whole SenderChannelProducerCursor, so the struct *is* the entry --
        // require equality, not fit.
        TT_FATAL(
            sizeof(tt::tt_fabric::SenderChannelProducerCursor) == noc_aligned_address_size_bytes_,
            "SenderChannelProducerCursor is {} B but the per-channel buffer index entry is {} B; they must match",
            sizeof(tt::tt_fabric::SenderChannelProducerCursor),
            noc_aligned_address_size_bytes_);
        buffer_index_regions_[type] =
            MemoryRegion(current_address, noc_aligned_address_size_bytes_, config.num_channels);
        current_address = buffer_index_regions_[type].get_end_address();

        // Channel buffer region: actual data buffers per channel
        size_t channel_size_bytes = config.num_buffers_per_channel * config.buffer_size_bytes;
        channel_buffer_regions_[type] = MemoryRegion(current_address, channel_size_bytes, config.num_channels);
        current_address = channel_buffer_regions_[type].get_end_address();
    }

    memory_map_end_address_ = current_address;

    core_type_index_ = hal.get_programmable_core_type_index(tt::tt_metal::HalProgrammableCoreType::TENSIX);

    TT_FATAL(
        memory_map_end_address_ <= l1_end_address,
        "Memory map end address: {} is greater than allocated L1 end address: {}",
        memory_map_end_address_,
        l1_end_address);
}

// Getters
size_t FabricTensixDatamoverBaseConfig::get_num_channels(ChannelTypes channel_type) const {
    // Return the number of channels for the specific channel type
    TT_FATAL(
        channel_configs_.contains(channel_type),
        "Channel type {} not found in channel_configs_",
        static_cast<uint32_t>(channel_type));
    return channel_configs_.at(channel_type).num_channels;
}

size_t FabricTensixDatamoverBaseConfig::get_total_num_channels() const {
    // Return the total number of channels across all channel types
    return num_total_channels_;
}

size_t FabricTensixDatamoverBaseConfig::get_num_buffers(ChannelTypes channel_type) const {
    // Return number of buffers for the specific channel type
    TT_FATAL(
        channel_configs_.contains(channel_type),
        "Channel type {} not found in channel_configs_",
        static_cast<uint32_t>(channel_type));
    return channel_configs_.at(channel_type).num_buffers_per_channel;
}

size_t FabricTensixDatamoverBaseConfig::get_buffer_size_bytes(ChannelTypes channel_type) const {
    // Return buffer size for the specific channel type
    TT_FATAL(
        channel_configs_.contains(channel_type),
        "Channel type {} not found in channel_configs_",
        static_cast<uint32_t>(channel_type));
    return channel_configs_.at(channel_type).buffer_size_bytes;
}

const std::map<ChannelTypes, ChannelTypeConfig>& FabricTensixDatamoverBaseConfig::get_channel_configs() const {
    return channel_configs_;
}

size_t FabricTensixDatamoverBaseConfig::get_status_address() const { return status_region_.get_address(); }

size_t FabricTensixDatamoverBaseConfig::get_termination_signal_address() const {
    return termination_signal_region_.get_address();
}

size_t FabricTensixDatamoverBaseConfig::get_channel_credits_stream_id(
    ChannelTypes channel_type, uint32_t channel_id) const {
    validate_channel_id(channel_type, channel_id);
    return get_channel_global_offset(channel_type, channel_id);
}

size_t FabricTensixDatamoverBaseConfig::get_channel_base_address(ChannelTypes channel_type, uint32_t channel_id) const {
    validate_channel_id(channel_type, channel_id);
    return channel_buffer_regions_.at(channel_type).get_address(channel_id);
}

size_t FabricTensixDatamoverBaseConfig::get_connection_info_address(
    ChannelTypes channel_type, uint32_t channel_id) const {
    validate_channel_id(channel_type, channel_id);
    return connection_info_regions_.at(channel_type).get_address(channel_id);
}

size_t FabricTensixDatamoverBaseConfig::get_connection_handshake_address(
    ChannelTypes channel_type, uint32_t channel_id) const {
    validate_channel_id(channel_type, channel_id);
    return connection_handshake_regions_.at(channel_type).get_address(channel_id);
}

size_t FabricTensixDatamoverBaseConfig::get_flow_control_address(ChannelTypes channel_type, uint32_t channel_id) const {
    validate_channel_id(channel_type, channel_id);
    return flow_control_regions_.at(channel_type).get_address(channel_id);
}

size_t FabricTensixDatamoverBaseConfig::get_buffer_index_address(ChannelTypes channel_type, uint32_t channel_id) const {
    validate_channel_id(channel_type, channel_id);
    return buffer_index_regions_.at(channel_type).get_address(channel_id);
}

size_t FabricTensixDatamoverBaseConfig::get_memory_map_end_address() const { return memory_map_end_address_; }

// Setters
void FabricTensixDatamoverBaseConfig::set_num_full_size_channel_iters(size_t new_val) {
    TT_FATAL(!channel_configs_.empty(), "Cannot set iterations when no channels exist");
    TT_FATAL(new_val > 0, "Number of iterations must be greater than 0");
    num_full_size_channel_iters_ = new_val;
}

void FabricTensixDatamoverBaseConfig::set_num_iters_between_teardown_checks(size_t new_val) {
    TT_FATAL(new_val > 0, "Setting num iters b/w teardown checks to 0 will result in no data being sent");
    num_iters_between_teardown_checks_ = new_val;
}

void FabricTensixDatamoverBaseConfig::set_wait_for_fabric_endpoint_ready(bool wait_for_ready) {
    wait_for_fabric_endpoint_ready_ = wait_for_ready;
}

void FabricTensixDatamoverBaseConfig::set_fabric_endpoint_channel_num_buffers(size_t num_buffers) {
    fabric_endpoint_channel_num_buffers_ = num_buffers;
}

void FabricTensixDatamoverBaseConfig::set_fabric_endpoint_status_address(size_t address) {
    fabric_endpoint_status_address_ = address;
}

std::vector<std::pair<size_t, size_t>> FabricTensixDatamoverBaseConfig::get_memory_regions_to_clear() const {
    std::vector<std::pair<size_t, size_t>> regions;
    regions.reserve(1 + 3 * channel_configs_.size());

    // Always clear termination signal region
    regions.push_back({termination_signal_region_.get_address(), termination_signal_region_.get_total_size()});

    // Clear per-channel-type regions
    for (const auto& [type, config] : channel_configs_) {
        regions.push_back(
            {connection_handshake_regions_.at(type).get_address(),
             connection_handshake_regions_.at(type).get_total_size()});
        regions.push_back(
            {flow_control_regions_.at(type).get_address(), flow_control_regions_.at(type).get_total_size()});
        regions.push_back(
            {buffer_index_regions_.at(type).get_address(), buffer_index_regions_.at(type).get_total_size()});
    }

    return regions;
}

std::vector<uint32_t> FabricTensixDatamoverBaseConfig::get_run_time_args(
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id,
    uint32_t link_idx,
    tt::tt_metal::Program& program,
    const tt::tt_metal::CoreCoord& logical_core) const {
    std::vector<uint32_t> args;

    auto regions_to_clear = get_memory_regions_to_clear();
    const auto num_regions_to_clear = regions_to_clear.size();
    args.reserve((num_regions_to_clear * 2) + 1);
    args.push_back(static_cast<uint32_t>(num_regions_to_clear));
    for (const auto& [address, size] : regions_to_clear) {
        args.push_back(static_cast<uint32_t>(address));
        args.push_back(static_cast<uint32_t>(size));
    }

    tt::tt_fabric::append_fabric_connection_rt_args<tt::tt_metal::Program>(
        fabric_context_,
        src_fabric_node_id,
        dst_fabric_node_id,
        link_idx,
        program,
        logical_core,
        args,
        CoreType::WORKER);

    return args;
}

// Helper methods
void FabricTensixDatamoverBaseConfig::validate_channel_id(ChannelTypes channel_type, size_t channel_id) const {
    // Validate that the channel_id is valid for this specific channel type
    TT_FATAL(
        channel_configs_.contains(channel_type),
        "Channel type {} not found in channel_configs_",
        static_cast<uint32_t>(channel_type));
    const auto& config = channel_configs_.at(channel_type);

    TT_FATAL(
        channel_id < config.num_channels,
        "Invalid channel id {} for channel type {}. This type has {} channels",
        channel_id,
        static_cast<uint32_t>(channel_type),
        config.num_channels);
}

size_t FabricTensixDatamoverBaseConfig::get_channel_global_offset(ChannelTypes channel_type, size_t channel_id) const {
    // Calculate global offset by summing channels from all channel types before this one
    size_t global_offset = 0;
    for (const auto& [type, config] : channel_configs_) {
        if (type == channel_type) {
            return global_offset + channel_id;
        }
        global_offset += config.num_channels;
    }

    TT_THROW("Channel type {} not found in configuration", static_cast<uint32_t>(channel_type));
}

// ==================================================================================================
// FabricTensixDatamoverMuxConfig Implementation
// ==================================================================================================

FabricTensixDatamoverMuxConfig::FabricTensixDatamoverMuxConfig(
    const FabricContext& fabric_context,
    const FabricTensixDatamoverConfig& tensix_config,
    const std::map<ChannelTypes, ChannelTypeConfig>& channel_type_configs,
    size_t base_l1_address,
    size_t l1_end_address) :
    FabricTensixDatamoverBaseConfig(
        fabric_context,
        tensix_config,
        channel_type_configs,  // Pass map directly, already sorted!
        base_l1_address,
        l1_end_address) {
    TT_FATAL(
        memory_map_end_address_ <= l1_end_address,
        "Mux memory map end address: {} exceeds allocated L1 end address: {}",
        memory_map_end_address_,
        l1_end_address);
}

std::vector<uint32_t> FabricTensixDatamoverMuxConfig::get_compile_time_args() const {
    const auto& fabric_router_config =
        fabric_context_.get_builder_context().get_fabric_router_config(fabric_context_.get_fabric_tensix_config());

    auto* channel_allocator = fabric_router_config.channel_allocator.get();
    auto* const static_channel_allocator =
        dynamic_cast<tt::tt_fabric::FabricStaticSizedChannelsAllocator*>(channel_allocator);
    TT_FATAL(static_channel_allocator != nullptr, "Channel allocator must be a FabricStaticSizedChannelsAllocator.");

    fabric_endpoint_channel_num_buffers_ = static_channel_allocator->get_sender_channel_number_of_slots(0);
    fabric_endpoint_status_address_ = fabric_router_config.edm_status_address;
    wait_for_fabric_endpoint_ready_ = true;

    TT_FATAL(fabric_endpoint_channel_num_buffers_ > 0, "fabric_endpoint_channel_num_buffers_ must be larger than 0");
    TT_FATAL(fabric_endpoint_status_address_ != 0, "fabric_endpoint_status_address_ must not be invalid address 0");

    // Build compile time args - organized by channel type
    uint32_t num_channel_types = static_cast<uint32_t>(channel_configs_.size());

    std::vector<uint32_t> ct_args = {
        static_cast<uint32_t>(num_total_channels_),           // 0: total number of channels across all types
        static_cast<uint32_t>(status_region_.get_address()),  // 1
        static_cast<uint32_t>(termination_signal_region_.get_address()),          // 2
        static_cast<uint32_t>(local_fabric_router_status_region_.get_address()),  // 3
        static_cast<uint32_t>(fabric_endpoint_status_address_),                   // 4
        static_cast<uint32_t>(fabric_endpoint_channel_num_buffers_),              // 5
        static_cast<uint32_t>(num_full_size_channel_iters_),                      // 6
        static_cast<uint32_t>(num_iters_between_teardown_checks_),                // 7
        static_cast<uint32_t>(core_type_index_),                                  // 8
        (uint32_t)wait_for_fabric_endpoint_ready_,                                // 9
        num_channel_types                                                         // 10: number of channel types
    };

    constexpr uint32_t base_channel_id = 0;
    // Append per-channel-type arrays (grouped by channel type, sorted by enum)
    for (const auto& [type, config] : channel_configs_) {
        ct_args.push_back(config.num_channels);
    }
    // Number of buffers per channel (one per channel type)
    for (const auto& [type, config] : channel_configs_) {
        ct_args.push_back(config.num_buffers_per_channel);
    }
    // Buffer size in bytes (one per channel type)
    for (const auto& [type, config] : channel_configs_) {
        ct_args.push_back(static_cast<uint32_t>(config.buffer_size_bytes));
    }
    // Connection info base addresses (one per channel type)
    for (const auto& [type, region] : connection_info_regions_) {
        ct_args.push_back(region.get_address(base_channel_id));
    }
    // Connection handshake base addresses (one per channel type)
    for (const auto& [type, region] : connection_handshake_regions_) {
        ct_args.push_back(region.get_address(base_channel_id));
    }
    // Flow control base addresses (one per channel type)
    for (const auto& [type, region] : flow_control_regions_) {
        ct_args.push_back(region.get_address(base_channel_id));
    }
    // Channel buffer base addresses (one per channel type)
    for (const auto& [type, region] : channel_buffer_regions_) {
        ct_args.push_back(region.get_address(base_channel_id));
    }

    return ct_args;
}

// ==================================================================================================
// FabricTensixDatamoverMuxBuilder Implementation
// ==================================================================================================

FabricTensixDatamoverMuxBuilder::FabricTensixDatamoverMuxBuilder(
    const tt::tt_metal::CoreCoord& my_core_logical,
    tt::tt_fabric::FabricNodeId local_fabric_node_id,
    tt::tt_fabric::FabricNodeId remote_fabric_node_id,
    uint32_t ethernet_channel_id,
    uint32_t link_idx,
    FabricTensixCoreType core_id,
    uint32_t noc_x,
    uint32_t noc_y,
    std::shared_ptr<FabricTensixDatamoverMuxConfig> config,
    eth_chan_directions direction) :
    FabricDatamoverBuilderBase(noc_x, noc_y, direction),
    my_core_logical_(my_core_logical),
    local_fabric_node_id_(local_fabric_node_id),
    remote_fabric_node_id_(remote_fabric_node_id),
    ethernet_channel_id_(ethernet_channel_id),
    link_idx_(link_idx),
    core_id_(core_id),
    config_(std::move(config)) {
    channel_connection_liveness_check_disable_array_.fill(false);
    TT_FATAL(config_ != nullptr, "Config cannot be null");
}

const char* FabricTensixDatamoverMuxBuilder::get_kernel_file_path() const {
    return "tt_metal/fabric/impl/kernels/edm_fabric/fabric_router_mux_extension.cpp";
}

tt::tt_fabric::SenderWorkerAdapterSpec FabricTensixDatamoverMuxBuilder::build_connection_to_fabric_channel(
    uint32_t channel_id) const {
    auto channel_type = tt::tt_fabric::ChannelTypes::ROUTER_CHANNEL;
    // minus one to skip the worker channel
    // passed in channel id: 1, 2, 3 for the downstream connections
    // corrected channel id: 0, 1, 2 for the downstream connections in ROUTER_CHANNEL
    channel_id -= 1;

    // skip the channel liveness check if it is used for upstream connection (persistent)
    channel_connection_liveness_check_disable_array_[channel_id] = true;

    return tt::tt_fabric::SenderWorkerAdapterSpec{
        noc_x_,                                                               // edm_noc_x
        noc_y_,                                                               // edm_noc_y
        config_->get_channel_base_address(channel_type, channel_id),          // edm_buffer_base_addr
        config_->get_num_buffers(channel_type),                               // num_buffers_per_channel
        config_->get_flow_control_address(channel_type, channel_id),          // edm_l1_sem_addr
        config_->get_connection_handshake_address(channel_type, channel_id),  // edm_connection_handshake_addr
        config_->get_connection_info_address(channel_type, channel_id),       // edm_worker_location_info_addr
        config_->get_buffer_size_bytes(channel_type),                         // buffer_size_bytes
        config_->get_buffer_index_address(channel_type, channel_id),          // buffer_index_semaphore_id
        tt::tt_fabric::eth_chan_directions::EAST                              // edm_direction
    };
}

void FabricTensixDatamoverMuxBuilder::append_upstream_routers_noc_xy(uint32_t noc_x, uint32_t noc_y) {
    upstream_routers_noc_x_.push_back(noc_x);
    upstream_routers_noc_y_.push_back(noc_y);
}

void FabricTensixDatamoverMuxBuilder::create_and_compile(tt::tt_metal::Program& program) {
    // Select processor and NOC based on core type
    tt::tt_metal::DataMovementProcessor processor = (core_id_ == FabricTensixCoreType::MUX)
                                                        ? tt::tt_metal::DataMovementProcessor::RISCV_0
                                                        : tt::tt_metal::DataMovementProcessor::RISCV_1;

    const tt::tt_metal::NOC noc = (core_id_ == FabricTensixCoreType::MUX) ? tt::tt_metal::NOC::RISCV_0_default
                                                                          : tt::tt_metal::NOC::RISCV_1_default;
    // Create the mux kernel
    auto mux_kernel = tt::tt_metal::CreateKernel(
        program,
        get_kernel_file_path(),
        my_core_logical_,
        tt::tt_metal::DataMovementConfig{
            .processor = processor, .noc = noc, .compile_args = get_compile_time_args(), .defines = {}});

    // Set runtime arguments
    tt::tt_metal::SetRuntimeArgs(program, mux_kernel, my_core_logical_, get_runtime_args(program));
}

std::vector<uint32_t> FabricTensixDatamoverMuxBuilder::get_channel_stream_ids(ChannelTypes channel_type) const {
    const auto& fabric_context = config_->get_fabric_context();
    size_t num_channels = config_->get_num_channels(channel_type);
    std::vector<uint32_t> fabric_stream_ids;

    switch (channel_type) {
        case ChannelTypes::WORKER_CHANNEL: {
            // Worker channels: one stream ID per channel
            for (size_t channel = 0; channel < num_channels; channel++) {
                fabric_stream_ids.push_back(config_->get_channel_credits_stream_id(channel_type, channel));
            }
            break;
        }
        case ChannelTypes::ROUTER_CHANNEL: {
            // Router channels: the free-slot registers of the fabric router's producer slots, read
            // from the fabric's shared stream assignment in FabricBuilderContext -- this mux
            // decrements them across the link, so the two must agree by construction, not by
            // sharing a constant table. (Express + MUX is guarded-unsupported.)
            const auto topology = fabric_context.get_fabric_topology();
            const StreamAssignment& assignment =
                fabric_context.get_builder_context().get_stream_assignment(local_fabric_node_id_.mesh_id);
            switch (topology) {
                case tt::tt_fabric::Topology::NeighborExchange:
                    TT_THROW("NeighborExchange topology has not been tested in MUX mode");
                    break;
                case tt::tt_fabric::Topology::Linear:
                case tt::tt_fabric::Topology::Ring:
                    // 1D: the single forwarding producer's free-slot register.
                    fabric_stream_ids = {assignment.id(StreamRole::SENDER_FREE_SLOTS, 0, 1)};
                    break;
                case tt::tt_fabric::Topology::Mesh:
                case tt::tt_fabric::Topology::Torus:
                    // 2D: the three non-self cardinal producers' free-slot registers.
                    fabric_stream_ids = {
                        assignment.id(StreamRole::SENDER_FREE_SLOTS, 0, 1),
                        assignment.id(StreamRole::SENDER_FREE_SLOTS, 0, 2),
                        assignment.id(StreamRole::SENDER_FREE_SLOTS, 0, 3)};
                    break;
                default: TT_THROW("Unknown fabric topology: {}", enchantum::to_string(topology)); break;
            }
            break;
        }
        default: TT_THROW("Unknown channel type: {}", static_cast<uint32_t>(channel_type)); break;
    }

    TT_FATAL(
        num_channels == fabric_stream_ids.size(),
        "Channel type {} expects {} channels but got {} stream IDs",
        static_cast<uint32_t>(channel_type),
        num_channels,
        fabric_stream_ids.size());

    return fabric_stream_ids;
}

std::vector<uint32_t> FabricTensixDatamoverMuxBuilder::get_persistent_channels_flags(ChannelTypes channel_type) const {
    size_t num_channels = config_->get_num_channels(channel_type);
    std::vector<uint32_t> is_persistent_channels(num_channels, 0);

    switch (channel_type) {
        case ChannelTypes::ROUTER_CHANNEL: {
            // Router channels: check liveness array for persistent connections (e.g., to upstream fabric routers)
            for (size_t i = 0; i < num_channels; i++) {
                if (channel_connection_liveness_check_disable_array_[i]) {
                    is_persistent_channels[i] = 1;
                }
            }
            break;
        }
        case ChannelTypes::WORKER_CHANNEL: break;  // Worker channels: always non-persistent
        default: TT_THROW("Unknown channel type: {}", static_cast<uint32_t>(channel_type)); break;
    }

    return is_persistent_channels;
}

std::vector<uint32_t> FabricTensixDatamoverMuxBuilder::get_compile_time_args() const {
    const auto& fabric_context = config_->get_fabric_context();
    const auto fabric_tensix_config = fabric_context.get_fabric_tensix_config();
    const auto& fabric_router_config =
        fabric_context.get_builder_context().get_fabric_router_config(fabric_tensix_config);

    auto ct_args = config_->get_compile_time_args();

    // Add bubble flow control flag, then upstream routers count and sync address
    // Order must match kernel expectations: bubble_flow_control, num_upstream_routers, sync_address
    ct_args.push_back(fabric_context.is_bubble_flow_control_enabled());
    ct_args.push_back(static_cast<uint32_t>(upstream_routers_noc_x_.size()));
    ct_args.push_back(fabric_router_config.edm_local_tensix_sync_address);

    // Append stream IDs and persistent flags grouped by channel type
    // For each channel type: [stream_ids...], [persistent_flags...]
    for (const auto& [type, config] : config_->get_channel_configs()) {
        auto fabric_stream_ids = get_channel_stream_ids(type);
        ct_args.insert(ct_args.end(), fabric_stream_ids.begin(), fabric_stream_ids.end());
    }

    for (const auto& [type, config] : config_->get_channel_configs()) {
        auto is_persistent_channels = get_persistent_channels_flags(type);
        ct_args.insert(ct_args.end(), is_persistent_channels.begin(), is_persistent_channels.end());
    }

    // The sender channels' traffic-injection flags (bubble flow control)
    for (bool is_injection : sender_channel_is_traffic_injection_channel_array) {
        ct_args.push_back(is_injection ? 1 : 0);
    }

    // Add direction
    ct_args.push_back(static_cast<uint32_t>(direction_));

    return ct_args;
}

std::vector<uint32_t> FabricTensixDatamoverMuxBuilder::get_runtime_args(tt::tt_metal::Program& program) const {
    auto config_runtime_args =
        config_->get_run_time_args(local_fabric_node_id_, remote_fabric_node_id_, link_idx_, program, my_core_logical_);

    std::vector<uint32_t> runtime_args;
    runtime_args.reserve(upstream_routers_noc_x_.size() + upstream_routers_noc_y_.size() + config_runtime_args.size());
    runtime_args.insert(runtime_args.end(), upstream_routers_noc_x_.begin(), upstream_routers_noc_x_.end());
    runtime_args.insert(runtime_args.end(), upstream_routers_noc_y_.begin(), upstream_routers_noc_y_.end());
    runtime_args.insert(runtime_args.end(), config_runtime_args.begin(), config_runtime_args.end());
    return runtime_args;
}

}  // namespace tt::tt_fabric
