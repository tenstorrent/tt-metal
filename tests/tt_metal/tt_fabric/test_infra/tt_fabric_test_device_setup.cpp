// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <limits>
#include <set>
#include <string>
#include <unordered_set>

#include <tt_stl/reflection.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt_fabric_test_device_setup.hpp"
#include "tt_metal/fabric/fabric_vc2_connection.hpp"
#include "tt_metal/fabric/mcast_reverse_tree.hpp"
#include "kernels/tt_fabric_test_pattern.hpp"

namespace tt::tt_fabric::fabric_tests {

namespace {

// Pages in flight between the payload generator and the sender. The sender holds up to half of them until its next
// flush.
constexpr uint32_t sfpu_payload_ring_pages() { return 8; }

// What makes two kernels on different cores the same kernel (TT_FABRIC_TEST_PERF_HOST_DETAIL kernel counts).
size_t kernel_signature(
    const char* processor,
    const std::string& src,
    uint32_t noc,
    const std::vector<uint32_t>& ct_args,
    const std::map<std::string, std::string>& defines) {
    std::string key = fmt::format("{}|{}|{}|", processor, src, noc);
    for (uint32_t arg : ct_args) {
        key += fmt::format("{},", arg);
    }
    for (const auto& [name, value] : defines) {
        key += fmt::format("|{}={}", name, value);
    }
    return std::hash<std::string>{}(key);
}

// Whether the sender kernel sends a payload for this config (the ntypes with a write); matches the kernel's
// payload_size_bytes > 0.
bool sender_config_carries_payload(const TestTrafficSenderConfig& config) {
    const auto type = config.parameters.noc_send_type.type;
    return type == NocSendType::NOC_UNICAST_WRITE || type == NocSendType::NOC_UNICAST_SCATTER_WRITE ||
           type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC;
}

// Int32 tiles a payload of this size takes on the compute engine.
uint32_t sfpu_payload_tiles(uint32_t payload_bytes) { return (payload_bytes + SFPU_TILE_BYTES - 1) / SFPU_TILE_BYTES; }

// The sender kernel keeps one payload buffer per config, back to back from the payload region's start
// (SenderKernelMemoryMap::get_payload_buffer_address), and only checks the end with a device ASSERT. Fails on the host
// when they would run past the end of L1, for example when one core takes hundreds of configs.
void check_sender_payload_buffers_fit(const TestSender& sender, const SenderMemoryMap& memory_map) {
    uint32_t payload_bytes = 0;
    for (const auto& config_and_keys : sender.configs_) {
        const auto& config = config_and_keys.first;
        if (sender_config_carries_payload(config)) {
            payload_bytes += config.parameters.payload_size_bytes;
        }
    }
    const uint32_t region_end = memory_map.highest_usable_address;
    const uint32_t region_bytes = region_end - memory_map.payload_buffers.start;
    TT_FATAL(
        payload_bytes <= region_bytes,
        "Sender core {} has {} configs whose payload buffers take {} B, more than the {} B payload region "
        "[{:#x}, {:#x}). Spread the configs over more sender cores in the test or use smaller packets.",
        sender.get_core().str(),
        sender.configs_.size(),
        payload_bytes,
        region_bytes,
        memory_map.payload_buffers.start,
        region_end);
}

// Base of a payload generator's page ring of pages of the given tiles, at the top of the sender's L1 region.
uint32_t sfpu_payload_ring_base(const SenderMemoryMap& memory_map, uint32_t page_tiles) {
    const uint32_t ring_bytes = sfpu_payload_ring_pages() * page_tiles * SFPU_TILE_BYTES;
    return (memory_map.highest_usable_address - ring_bytes) & ~uint32_t{63};
}

// Which of the sender's configs take their payloads from the core's compute engine (the SFPU generates them) rather
// than the sender (BRISC) filling them itself: validated traffic, on a core with at most SFPU_PAYLOAD_MAX_CONFIGS
// configs whose payload buffers stay below the generator's page ring. The sender fills the others itself.
std::vector<bool> sfpu_payload_configs(
    const TestSender& sender, bool benchmark_mode, const SenderMemoryMap& memory_map) {
    std::vector<bool> sfpu(sender.configs_.size(), false);

    // SFPU not used in benchmark mode as no payloads are generated there. We also don't use SFPU if we can't fit
    // the number of sender configs into the SFPU. A stream sender sends its segments in stream order, not the strict
    // round-robin order the generator produces pages in, so it fills its own payloads.
    if (benchmark_mode || sender.stream_.has_value() || sender.configs_.size() > SFPU_PAYLOAD_MAX_CONFIGS) {
        return sfpu;
    }
    uint32_t page_tiles = 0;
    uint32_t payload_buffers_end = memory_map.payload_buffers.start;  // the sender kernel's one payload per config
    for (size_t i = 0; i < sender.configs_.size(); i++) {
        const auto& config = sender.configs_[i].first;
        if (sender_config_carries_payload(config)) {
            const uint32_t tiles = sfpu_payload_tiles(config.parameters.payload_size_bytes);
            sfpu[i] = tiles <= SFPU_PAYLOAD_MAX_TILES;
            page_tiles = std::max(page_tiles, sfpu[i] ? tiles : 0);
            payload_buffers_end += config.parameters.payload_size_bytes;
        }
    }

    // If we can't fit the number of sender configs into the dedicated SFPU page ring, fallback to
    // sender (brisc) generating payload itself.
    if (page_tiles > 0 && payload_buffers_end > sfpu_payload_ring_base(memory_map, page_tiles)) {
        std::fill(sfpu.begin(), sfpu.end(), false);
    }
    return sfpu;
}

// Which of the receiver's configs are verified on the core's compute engine rather than by the receiver: of its first
// SFPU_VERIFY_MAX_CONFIGS configs, those landing one payload slot per packet that the verifier can check, a write or
// scatter write of at most SFPU_PAYLOAD_MAX_TILES tiles in at most SFPU_VERIFY_MAX_SEGMENTS chunks, whose size keeps
// every slot 16 B aligned for the unpacker and whose ring has fewer than 65536 slots (a CB's free-space count is
// 16-bit). None in benchmark mode, or when a receive ring reaches the verifier's request and flag pages.
// A write that ends in a semaphore increment (fused write, or scatter write with atomic_inc) stays on the receiver:
// it checks the payload as soon as it sees the increment, so a write the increment overtook fails, while the verifier
// reads the slot later and would give a late write time to land.
std::vector<bool> sfpu_verify_configs(const TestReceiver& receiver, bool benchmark_mode) {
    std::vector<bool> sfpu(receiver.configs_.size(), false);
    if (benchmark_mode) {
        return sfpu;
    }
    const uint32_t control_base = sfpu_verify_control_base();
    for (const auto& [config, _] : receiver.configs_) {
        if (config.target_address + config.payload_buffer_size > control_base) {
            return sfpu;
        }
    }
    for (size_t i = 0; i < std::min<size_t>(receiver.configs_.size(), SFPU_VERIFY_MAX_CONFIGS); i++) {
        const auto& config = receiver.configs_[i].first;
        const auto type = config.parameters.noc_send_type.type;
        const uint32_t bytes = config.parameters.payload_size_bytes;
        if ((type != NocSendType::NOC_UNICAST_WRITE && type != NocSendType::NOC_UNICAST_SCATTER_WRITE) ||
            bytes == 0 || sfpu_payload_tiles(bytes) > SFPU_PAYLOAD_MAX_TILES || bytes % 16 != 0 ||
            config.payload_buffer_size / bytes > std::numeric_limits<uint16_t>::max()) {
            continue;
        }
        if (type == NocSendType::NOC_UNICAST_SCATTER_WRITE) {
            const auto& chunks = config.parameters.scatter_chunk_sizes;
            if (config.parameters.noc_send_type.options_or_default<ScatterWriteOptions>().atomic_inc ||
                chunks.size() > SFPU_VERIFY_MAX_SEGMENTS ||
                std::any_of(chunks.begin(), chunks.end(), [](uint32_t chunk) { return chunk % 4 != 0; })) {
                continue;
            }
        }
        sfpu[i] = true;
    }
    return sfpu;
}

// Returns the canonical root outputs, which may fan out even without express routing.
// Per-axis topology is available for every valid 2D mesh.
std::vector<RoutingDirection> mcast_outgoing_directions(
    const FabricNodeId& src_node_id, const std::unordered_map<RoutingDirection, uint32_t>& hops) {
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto* y_rings = control_plane.axis_topology(src_node_id.mesh_id, 0);
    const auto* x_rings = control_plane.axis_topology(src_node_id.mesh_id, 1);
    TT_FATAL(y_rings != nullptr && x_rings != nullptr, "Missing 2D axis topology for multicast source {}", src_node_id);

    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto coord = mesh_graph.chip_to_coordinate(src_node_id.mesh_id, src_node_id.chip_id);
    const auto hop_count = [&](RoutingDirection direction) {
        const auto it = hops.find(direction);
        return it == hops.end() ? 0 : static_cast<int>(it->second);
    };

    std::string failure;
    const auto directions = mcast_root_output_directions(
        mesh_graph,
        src_node_id.mesh_id,
        *y_rings,
        *x_rings,
        static_cast<int>(coord[0]),
        static_cast<int>(coord[1]),
        hop_count(RoutingDirection::N),
        hop_count(RoutingDirection::S),
        hop_count(RoutingDirection::E),
        hop_count(RoutingDirection::W),
        &failure);

    TT_FATAL(failure.empty(), "2D multicast from {} could not be encoded: {}", src_node_id, failure);
    TT_FATAL(!directions.empty(), "2D multicast from {} reaches nothing outside its own chip", src_node_id);
    TT_FATAL(
        directions.size() <= MAX_MCAST_INJECTIONS,
        "2D multicast from {} has a canonical root action with {} outputs, more than the {} the "
        "sender kernel can inject into. A root cannot have more outputs than the mesh has ports, so this "
        "means the encoder produced an action the codec forbids.",
        src_node_id,
        directions.size(),
        MAX_MCAST_INJECTIONS);
    return directions;
}

}  // namespace

std::vector<RoutingDirection> get_sender_outgoing_directions(
    const IRouteManager& route_manager,
    const FabricNodeId& src_node_id,
    const std::optional<std::unordered_map<RoutingDirection, uint32_t>>& hops,
    const FabricNodeId& dst_node_id,
    ChipSendType chip_send_type,
    bool is_2D_routing_enabled,
    tt::tt_fabric::Topology topology) {
    if (hops.has_value() && chip_send_type == ChipSendType::CHIP_MULTICAST && is_2D_routing_enabled) {
        return mcast_outgoing_directions(src_node_id, hops.value());
    }

    // Special handling: For torus 2D unicast, we have bugs where we try to follow the input hop count
    // but the routing tables cause packets to fail to reach the destination properly in some cases,
    // due to torus links. In this case, we use node IDs instead of hops.
    const bool is_torus_2d_unicast = topology == tt::tt_fabric::Topology::Torus && is_2D_routing_enabled &&
                                     chip_send_type == ChipSendType::CHIP_UNICAST;
    const bool has_z_hop = hops.has_value() && hops->contains(RoutingDirection::Z) && hops->at(RoutingDirection::Z) > 0;
    if (hops.has_value() && (!is_torus_2d_unicast || has_z_hop)) {
        return {route_manager.get_forwarding_direction(hops.value())};
    }
    return {route_manager.get_forwarding_direction(src_node_id, dst_node_id)};
}

// ====================================
// FabricConnectionManager Implementation
// ====================================

void FabricConnectionManager::register_client(
    const tt::tt_metal::CoreCoord& core,
    TestWorkerType worker_type,
    const ConnectionKey& key,
    const FabricNodeId& next_hop_dst) {
    auto [it, inserted] = connections_.try_emplace(key);
    auto& conn = it->second;

    if (inserted) {
        conn.next_hop_dst = next_hop_dst;
    } else {
        // (eth_chan, vc_id) uniquely determines the next-hop neighbor; enforce that every
        // registration for the same key resolves to the same first-hop dst. Use TT_FATAL
        // (not TT_ASSERT) so this invariant holds in release builds as well — silently
        // continuing with a mismatched next_hop_dst would emit wrong RT-args downstream.
        TT_FATAL(
            conn.next_hop_dst == next_hop_dst,
            "ConnectionKey (dir={}, link={}, vc={}, eth_chan={}) registered with conflicting "
            "next-hop dsts: existing={}, new={}",
            static_cast<int>(key.direction),
            key.link_idx,
            static_cast<uint32_t>(key.vc_id),
            static_cast<uint32_t>(key.eth_chan),
            conn.next_hop_dst,
            next_hop_dst);
    }

    // Store worker type for this core (for channel assignment later)
    conn.core_worker_types[core] = worker_type;

    // Add to appropriate set based on worker type
    // Each worker type has its own set for proper tracking
    switch (worker_type) {
        case TestWorkerType::SENDER:
            conn.sender_cores.insert(core);
            sender_core_to_keys_[core].insert(key);
            break;
        case TestWorkerType::RECEIVER:
            conn.receiver_cores.insert(core);
            receiver_core_to_keys_[core].insert(key);
            break;
        case TestWorkerType::SYNC:
            conn.sync_cores.insert(core);
            sync_core_to_keys_[core].insert(key);
            break;
        case TestWorkerType::MUX:
            TT_FATAL(false, "MUX should not be registered as a client via register_client()");
            break;
        case TestWorkerType::STIMULUS:
            TT_FATAL(false, "A stimulus core has no fabric connection to register");
            break;
    }
}

void FabricConnectionManager::process(
    LocalDeviceCoreAllocator& local_alloc,
    TestDevice* test_device_ptr,
    const std::shared_ptr<IDeviceInfoProvider>& device_info_provider) {
    for (auto& [key, conn] : connections_) {
        // Mux is needed if more than 1 client (any type) uses this link
        size_t total_clients = conn.sender_cores.size() + conn.receiver_cores.size() + conn.sync_cores.size();
        conn.needs_mux = total_clients > 1;

        if (conn.needs_mux) {
            assign_and_validate_channels(conn, key);

            // Allocate mux core on-demand from local allocator
            auto mux_core = local_alloc.allocate_core();
            TT_FATAL(
                mux_core.has_value(),
                "No pristine cores available for mux on device {} for connection dir={} link={}. "
                "Consider optimizing core placement or reducing worker cores.",
                test_device_ptr->get_node_id(),
                key.direction,
                key.link_idx);

            // Store the connection key -> mux core mapping
            mux_cores_[key] = mux_core.value();
            mux_core_to_key_[mux_core.value()] = key;

            // mux config shouldnt exist already (one config per connection/mux)
            TT_FATAL(
                !mux_configs_.contains(mux_core.value()),
                "Mux config already exists for mux core {}",
                mux_core.value());

            // Create and store mux config for this connection key
            // Count channels by type using worker types
            uint8_t num_full_size_channels = 0;
            uint8_t num_header_only_channels = 0;
            for (const auto& [core, worker_type] : conn.core_worker_types) {
                if (get_required_channel_type(worker_type) == FabricMuxChannelType::FULL_SIZE_CHANNEL) {
                    num_full_size_channels++;
                } else {
                    num_header_only_channels++;
                }
            }

            if (perf_breakdown::enabled()) {
                perf_breakdown::Collector::get().add_mux(num_full_size_channels, num_header_only_channels);
            }

            const uint8_t num_buffers_full_size_channel = MUX_BUFFERS_PER_CHANNEL;
            const uint8_t num_buffers_header_only_channel = MUX_BUFFERS_PER_CHANNEL;
            const size_t buffer_size_bytes_full_size_channel = device_info_provider->get_channel_buffer_size_bytes();
            const size_t mux_base_l1_address = device_info_provider->get_l1_unreserved_base();

            // Create the mux config
            mux_configs_.emplace(
                mux_core.value(),
                std::make_unique<FabricMuxConfig>(
                    device_info_provider->get_mesh_device(),
                    num_full_size_channels,
                    num_header_only_channels,
                    num_buffers_full_size_channel,
                    num_buffers_header_only_channel,
                    buffer_size_bytes_full_size_channel,
                    mux_base_l1_address));

            // Track all mux client cores
            for (const auto& [client_core, _] : conn.channel_map) {
                all_mux_client_cores_.insert(client_core);
            }

            if (num_full_size_channels > 0) {
                mux_configs_.at(mux_core.value())->set_num_full_size_channel_iters(MUX_FULL_SIZE_CHANNEL_ITERS);
            }

            test_device_ptr->add_mux_worker_config(
                mux_core.value(), mux_configs_.at(mux_core.value()).get(), key, conn.next_hop_dst);
        }
    }

    // Designate first mux client (in deterministic order) as global termination master
    if (!all_mux_client_cores_.empty()) {
        global_termination_master_ = *all_mux_client_cores_.begin();
    }
}

std::unordered_map<RoutingDirection, std::set<uint32_t>> FabricConnectionManager::get_used_fabric_links() const {
    std::unordered_map<RoutingDirection, std::set<uint32_t>> result;
    for (const auto& [key, conn] : connections_) {
        result[key.direction].insert(key.link_idx);
    }
    return result;
}

std::vector<ConnectionKey> FabricConnectionManager::get_connection_keys_for_core(
    const tt::tt_metal::CoreCoord& core, TestWorkerType worker_type) const {
    const auto* map = [&]() -> const std::unordered_map<tt::tt_metal::CoreCoord, std::set<ConnectionKey>>* {
        switch (worker_type) {
            case TestWorkerType::SENDER: return &sender_core_to_keys_;
            case TestWorkerType::RECEIVER: return &receiver_core_to_keys_;
            case TestWorkerType::SYNC: return &sync_core_to_keys_;
            case TestWorkerType::MUX:
                TT_FATAL(false, "MUX should not be registered as a client via get_connection_keys_for_core()");
            default: TT_FATAL(false, "Invalid worker type: {}", static_cast<int>(worker_type));
        }
        return nullptr;
    }();

    auto it = map->find(core);
    if (it != map->end()) {
        return std::vector<ConnectionKey>(it->second.begin(), it->second.end());
    }
    return {};
}

size_t FabricConnectionManager::get_connection_count_for_core(
    const tt::tt_metal::CoreCoord& core, TestWorkerType worker_type) const {
    auto keys = get_connection_keys_for_core(core, worker_type);
    return keys.size();
}

uint32_t FabricConnectionManager::get_connection_array_index_for_key(
    const tt::tt_metal::CoreCoord& core, TestWorkerType worker_type, const ConnectionKey& key) const {
    auto keys = get_connection_keys_for_core(core, worker_type);

    for (size_t i = 0; i < keys.size(); i++) {
        if (keys[i] == key) {
            return i;
        }
    }

    return UINT32_MAX;  // Not found
}

bool FabricConnectionManager::is_mux_client(const tt::tt_metal::CoreCoord& core) const {
    return all_mux_client_cores_.contains(core);
}

std::vector<uint32_t> FabricConnectionManager::generate_mux_termination_local_args_for_core(
    const tt::tt_metal::CoreCoord& core, const std::shared_ptr<IDeviceInfoProvider>& device_info_provider) const {
    // Not a mux client? Return empty vector
    if (!is_mux_client(core)) {
        return {};
    }

    const bool is_master = (core == global_termination_master_);

    std::vector<uint32_t> args = {
        is_master,                                                                 // is_master
        static_cast<uint32_t>(all_mux_client_cores_.size()),                       // num_mux_clients
        device_info_provider->get_worker_noc_encoding(global_termination_master_)  // master_noc_encoding
    };

    // If master, add mux termination info
    if (is_master) {
        // Arg 3: number of muxes to terminate
        args.push_back(static_cast<uint32_t>(mux_configs_.size()));

        // For each mux: x, y, signal_addr (triples, not NOC encoding)
        for (const auto& [mux_core, mux_config] : mux_configs_) {
            auto mux_virtual_core = device_info_provider->get_virtual_core_from_logical_core(mux_core);
            uint32_t signal_addr = mux_config->get_termination_signal_address();

            args.push_back(static_cast<uint32_t>(mux_virtual_core.x));
            args.push_back(static_cast<uint32_t>(mux_virtual_core.y));
            args.push_back(signal_addr);
        }
    }

    return args;
}

std::vector<uint32_t> FabricConnectionManager::generate_connection_args_for_core(
    const tt::tt_metal::CoreCoord& core,
    TestWorkerType worker_type,
    const std::shared_ptr<IDeviceInfoProvider>& device_info_provider,
    const FabricNodeId& fabric_node_id,
    tt::tt_metal::Program& program_handle) const {
    std::vector<uint32_t> rt_args;

    auto keys = get_connection_keys_for_core(core, worker_type);

    for (const auto& key : keys) {
        auto conn_it = connections_.find(key);
        if (conn_it == connections_.end()) {
            continue;
        }

        const auto& conn = conn_it->second;

        // Add connection type flag first
        rt_args.push_back(conn.needs_mux ? 1u : 0u);

        if (conn.needs_mux) {
            // Get the channel assignment for this core
            auto channel_it = conn.channel_map.find(core);
            TT_FATAL(
                channel_it != conn.channel_map.end(),
                "Core {} not found in channel map for connection dir={} link={}",
                core,
                static_cast<int>(key.direction),
                key.link_idx);
            uint8_t channel_id = static_cast<uint8_t>(channel_it->second);

            // Get the stored mux core location for this connection
            auto mux_core_it = mux_cores_.find(key);
            TT_FATAL(
                mux_core_it != mux_cores_.end(),
                "Mux core not found for connection dir={} link={}",
                static_cast<int>(key.direction),
                key.link_idx);
            const tt::tt_metal::CoreCoord& mux_core = mux_core_it->second;

            // Get the stored mux config using the mux core as key
            auto mux_config_it = mux_configs_.find(mux_core);
            TT_FATAL(
                mux_config_it != mux_configs_.end(),
                "Mux config not found for mux core {} (connection dir={} link={}, worker core={}). "
                "Did you call process() before creating kernels?",
                mux_core,
                static_cast<int>(key.direction),
                key.link_idx,
                core);

            const auto mux_virtual_core = device_info_provider->get_virtual_core_from_logical_core(mux_core);
            const auto& mux_config = mux_config_it->second;
            const auto channel_type = get_required_channel_type(worker_type);

            // kernel will allocate local semaphores (including status buffer for wait)
            std::vector<uint32_t> mux_rt_args = {
                mux_virtual_core.x,
                mux_virtual_core.y,
                mux_config->get_channel_credits_stream_id(channel_type, channel_id),
                mux_config->get_num_buffers(channel_type),
                static_cast<uint32_t>(mux_config->get_buffer_size_bytes(channel_type)),
                static_cast<uint32_t>(mux_config->get_channel_base_address(channel_type, channel_id)),
                static_cast<uint32_t>(mux_config->get_connection_info_address(channel_type, channel_id)),
                static_cast<uint32_t>(mux_config->get_connection_handshake_address(channel_type, channel_id)),
                static_cast<uint32_t>(mux_config->get_flow_control_address(channel_type, channel_id)),
                static_cast<uint32_t>(mux_config->get_buffer_index_address(channel_type, channel_id)),
                static_cast<uint32_t>(mux_config->get_status_address())};
            rt_args.insert(rt_args.end(), mux_rt_args.begin(), mux_rt_args.end());
        } else {
            // The first-hop neighbor is invariant per ConnectionKey and was recorded on
            // the Connection at registration time.
            const auto& neighbor_node_id = conn.next_hop_dst;
            if (key.use_vc2()) {
                append_fabric_vc2_connection_rt_args(
                    tt::tt_metal::MetalContext::instance().get_control_plane().get_fabric_context(),
                    fabric_node_id,
                    neighbor_node_id,
                    key.link_idx,
                    program_handle,
                    core,
                    rt_args);
            } else {
                append_fabric_connection_rt_args(
                    device_info_provider->get_mesh_device(),
                    fabric_node_id,
                    neighbor_node_id,
                    key.link_idx,
                    program_handle,
                    core,
                    rt_args);
            }
        }
    }

    return rt_args;
}

void FabricConnectionManager::assign_and_validate_channels(Connection& conn, const ConnectionKey& key) {
    uint32_t next_full_size = 0;
    uint32_t next_header_only = 0;

    for (const auto& [core, worker_type] : conn.core_worker_types) {
        FabricMuxChannelType channel_type = get_required_channel_type(worker_type);

        if (channel_type == FabricMuxChannelType::FULL_SIZE_CHANNEL) {
            conn.channel_map[core] = next_full_size++;
        } else {  // HEADER_ONLY_CHANNEL
            conn.channel_map[core] = next_header_only++;
        }
    }

    // A mux past its channel budget overflows its stack at runtime (see get_max_mux_channels), so fail here instead.
    const uint32_t max_channels = get_max_mux_channels();
    TT_FATAL(
        next_full_size + next_header_only <= max_channels,
        "Mux for connection direction={} link={} needs {} channels ({} full-size for senders, {} header-only for "
        "receivers and sync), but a mux serves at most {} on this arch. Put more receive configs on each core "
        "(receiver max_configs_per_core), use more links, or use fewer senders per link.",
        static_cast<int>(key.direction),
        key.link_idx,
        next_full_size + next_header_only,
        next_full_size,
        next_header_only,
        max_channels);
}

// ====================================
// TestWorker Implementation
// ====================================

TestWorker::TestWorker(
    tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src) :
    logical_core_(logical_core), test_device_ptr_(test_device_ptr) {
    if (kernel_src.has_value()) {
        this->kernel_src_ = std::string(kernel_src.value());
    }

    // populate worker id
}

void TestWorker::set_kernel_src(const std::string_view& kernel_src) { this->kernel_src_ = std::string(kernel_src); }

void TestWorker::create_kernel(
    const MeshCoordinate& device_coord,
    const std::vector<uint32_t>& ct_args,
    const std::vector<uint32_t>& rt_args,
    const std::vector<uint32_t>& local_args,
    uint32_t local_args_address,
    uint32_t local_args_capacity_bytes,
    const std::vector<std::pair<size_t, size_t>>& addresses_and_size_to_clear,
    tt::tt_metal::NOC noc_id,
    const std::map<std::string, std::string>& extra_defines) const {
    std::map<std::string, std::string> defines = extra_defines;
    if (perf_breakdown::enabled()) {
        defines["FABRIC_TEST_PERF_BREAKDOWN"] = "1";
        if (perf_breakdown::send_detail()) {
            defines["FABRIC_TEST_PERF_SEND_DETAIL"] = "1";
        }
        if (perf_breakdown::perf_sched()) {
            defines["FABRIC_TEST_PERF_SCHED"] = "1";
        }
        if (perf_breakdown::hot_detail_period() > 0) {
            defines["FABRIC_TEST_PERF_HOT_DETAIL"] = std::to_string(perf_breakdown::hot_detail_period());
        }
        perf_breakdown::Collector::get().add_kernel_created();
    }
    defines["FABRIC_TEST_SENDER_BATCH_PAGES"] = std::to_string(sfpu_payload_ring_pages() / 2);
    if (perf_breakdown::host_detail()) {
        perf_breakdown::Collector::get().add_kernel_signature(
            this->test_device_ptr_,
            this->kernel_src_,
            kernel_signature("dm", this->kernel_src_, static_cast<uint32_t>(noc_id), ct_args, defines));
    }
    if (perf_breakdown::host_detail()) {
        perf_breakdown::Collector::get().add_rt_args(rt_args.size());
    }
    this->test_device_ptr_->add_shared_kernel_core(
        {.src = this->kernel_src_, .noc = noc_id, .ct_args = ct_args, .defines = std::move(defines)},
        this->logical_core_,
        rt_args);

    perf_breakdown::ScopedDetail host_writes_phase("sub_ck_host_writes");

    // Set local args to memory buffer
    if (!local_args.empty()) {
        const size_t local_args_bytes = local_args.size() * sizeof(uint32_t);
        TT_FATAL(
            local_args_bytes <= local_args_capacity_bytes,
            "Local args for core {} need {} bytes but the local args region holds {}. This core owns too "
            "many traffic configs for the region; raise CommonMemoryMap::LOCAL_ARGS_BUFFER_SIZE or lower "
            "allocation_policies.sender.max_configs_per_core so the configs spread over more cores.",
            this->logical_core_.str(),
            local_args_bytes,
            local_args_capacity_bytes);

        this->test_device_ptr_->write_local_args(device_coord, this->logical_core_, local_args_address, local_args);
    }

    for (const auto& [address, num_bytes] : addresses_and_size_to_clear) {
        if (address == 0 || num_bytes == 0) {
            continue;
        }
        this->test_device_ptr_->zero_core_region(device_coord, this->logical_core_, address, num_bytes);
    }
}

// ====================================
// TestSender Implementation
// ====================================

TestSender::TestSender(
    tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src) :
    TestWorker(logical_core, test_device_ptr, kernel_src) {
    // TODO: init mem map?
}

void TestSender::add_config(TestTrafficSenderConfig config) {
    const std::vector<RoutingDirection> outgoing_directions = get_sender_outgoing_directions(
        *this->test_device_ptr_->route_manager_,
        this->test_device_ptr_->get_node_id(),
        config.hops,
        config.dst_node_ids[0],
        config.parameters.chip_send_type,
        config.parameters.is_2D_routing_enabled,
        config.parameters.topology);

    std::vector<ConnectionKey> fabric_connection_keys;
    fabric_connection_keys.reserve(outgoing_directions.size());
    for (const auto direction : outgoing_directions) {
        fabric_connection_keys.push_back(this->test_device_ptr_->register_fabric_connection(
            this->logical_core_,
            TestWorkerType::SENDER,
            this->test_device_ptr_->connection_manager_,
            direction,
            config.link_id,
            config.vc_id));
    }

    this->configs_.emplace_back(std::move(config), std::move(fabric_connection_keys));
}

bool TestSender::validate_results(std::vector<uint32_t>& data) const {
    bool pass = data[TT_FABRIC_STATUS_INDEX] == TT_FABRIC_STATUS_PASS;
    if (!pass) {
        const auto status = tt_fabric_status_to_string(data[TT_FABRIC_STATUS_INDEX]);
        log_error(tt::LogTest, "Sender on core {} failed with status: {}", this->logical_core_, status);
        return false;
    }

    uint32_t num_expected_packets = 0;
    for (const auto& [config, _] : this->configs_) {
        num_expected_packets += config.parameters.num_packets;
    }
    pass &= data[TT_FABRIC_WORD_CNT_INDEX] == num_expected_packets;
    if (!pass) {
        log_error(
            tt::LogTest,
            "Sender on core {} expected to send {} packets, sent {}",
            this->logical_core_,
            num_expected_packets,
            data[TT_FABRIC_WORD_CNT_INDEX]);
        return false;
    }

    return pass;
}

// ====================================
// TestStimulus Implementation
// ====================================

TestStimulus::TestStimulus(
    tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src) :
    TestWorker(logical_core, test_device_ptr, kernel_src) {}

uint32_t TestStimulus::add_flow(const TestStimulusFlowConfig& config) {
    TT_FATAL(
        this->flows_.size() < STIMULUS_MAX_FLOWS,
        "Stimulus core {} on {} holds at most {} host_rdma flows",
        this->logical_core_.str(),
        this->test_device_ptr_->get_node_id(),
        STIMULUS_MAX_FLOWS);
    TT_FATAL(
        config.request_bytes > 0 && config.request_bytes % sizeof(uint32_t) == 0,
        "A host_rdma request is a positive number of words, got {} bytes",
        config.request_bytes);

    this->flows_.push_back(config);
    return static_cast<uint32_t>(this->flows_.size() - 1);
}

StimulusFlowLayout TestStimulus::flow_layout(uint32_t flow_idx) const {
    const SenderMemoryMap& memory_map = *this->test_device_ptr_->sender_memory_map_;
    TT_FATAL(flow_idx < this->flows_.size(), "Stimulus core {} has no flow {}", this->logical_core_.str(), flow_idx);
    const TestStimulusFlowConfig& config = this->flows_[flow_idx];

    // A stimulus core has no credits to receive: its pointer words take the sender map's credit region.
    const uint32_t pointers_addr = memory_map.get_credit_addresses_base() + (flow_idx * 2 * STIMULUS_POINTER_STRIDE_BYTES);
    TT_FATAL(
        pointers_addr + (2 * STIMULUS_POINTER_STRIDE_BYTES) <=
            memory_map.get_credit_addresses_base() + memory_map.get_credit_addresses_size(),
        "Stimulus core {} has no room for the pointers of flow {}",
        this->logical_core_.str(),
        flow_idx);

    // The core's flows share its payload region equally.
    const uint32_t l1_alignment = this->test_device_ptr_->device_info_provider_->get_l1_alignment();
    const uint32_t region_base = tt::align(memory_map.payload_buffers.start, l1_alignment);
    const uint32_t num_flows = static_cast<uint32_t>(this->flows_.size());
    const uint32_t share_bytes =
        ((memory_map.payload_buffers.end() - region_base) / num_flows) / l1_alignment * l1_alignment;
    TT_FATAL(
        config.request_bytes <= share_bytes,
        "Stimulus core {} on {} has {} B of ring for each of its {} flows, less than one {} B request of flow {}. "
        "Spread the host_rdma senders over more cores.",
        this->logical_core_.str(),
        this->test_device_ptr_->get_node_id(),
        share_bytes,
        num_flows,
        config.request_bytes,
        flow_idx);
    const uint32_t slots = std::max<uint32_t>(1, std::min(RING_TARGET_BYTES, share_bytes) / config.request_bytes);

    return StimulusFlowLayout{
        .ring_base = region_base + (flow_idx * share_bytes),
        .ring_bytes = slots * config.request_bytes,
        .wrptr_addr = pointers_addr,
        .rdptr_addr = pointers_addr + STIMULUS_POINTER_STRIDE_BYTES};
}

bool TestStimulus::validate_results(std::vector<uint32_t>& data) const {
    if (data[TT_FABRIC_STATUS_INDEX] != TT_FABRIC_STATUS_PASS) {
        const auto status = tt_fabric_status_to_string(data[TT_FABRIC_STATUS_INDEX]);
        log_error(tt::LogTest, "Stimulus on core {} failed with status: {}", this->logical_core_, status);
        return false;
    }
    uint32_t num_expected_requests = 0;
    for (const auto& config : this->flows_) {
        num_expected_requests += config.num_requests;
    }
    if (data[TT_FABRIC_WORD_CNT_INDEX] != num_expected_requests) {
        log_error(
            tt::LogTest,
            "Stimulus on core {} expected to generate {} requests, generated {}",
            this->logical_core_,
            num_expected_requests,
            data[TT_FABRIC_WORD_CNT_INDEX]);
        return false;
    }
    return true;
}

// ====================================
// TestReceiver Implementation
// ====================================

TestReceiver::TestReceiver(
    tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src) :
    TestWorker(logical_core, test_device_ptr, kernel_src) {
    // TODO: init mem map?
}

void TestReceiver::add_config(TestTrafficReceiverConfig config) {
    std::optional<ConnectionKey> credit_connection_key;

    // Register with connection manager if flow control is enabled
    // Receivers need fabric connections to send credits back to senders
    if (config.parameters.enable_flow_control && config.receiver_credit_info.has_value()) {
        const auto& credit_info = config.receiver_credit_info.value();

        // Determine direction for credit return connection (back to sender)
        const auto dst_node_id = credit_info.sender_node_id;
        const auto src_node_id = this->test_device_ptr_->get_node_id();
        auto outgoing_direction = this->test_device_ptr_->get_forwarding_direction(src_node_id, dst_node_id);

        // Use common helper to register fabric connection for credit return
        credit_connection_key = this->test_device_ptr_->register_fabric_connection(
            this->logical_core_,
            TestWorkerType::RECEIVER,
            this->test_device_ptr_->connection_manager_,
            outgoing_direction,
            config.link_id,
            /*vc_id=*/0);
    }

    this->configs_.emplace_back(std::move(config), credit_connection_key);
}

bool TestReceiver::validate_results(std::vector<uint32_t>& data) const {
    bool pass = data[TT_FABRIC_STATUS_INDEX] == TT_FABRIC_STATUS_PASS;
    if (!pass) {
        const auto status = tt_fabric_status_to_string(data[TT_FABRIC_STATUS_INDEX]);
        log_error(tt::LogTest, "Receiver on core {} failed with status: {}", this->logical_core_, status);
        return false;
    }

    uint32_t num_expected_packets = 0;
    for (const auto& [config, credit_connection_key] : this->configs_) {
        num_expected_packets += config.parameters.num_packets;
    }
    pass &= data[TT_FABRIC_WORD_CNT_INDEX] == num_expected_packets;
    if (!pass) {
        log_error(
            tt::LogTest,
            "Receiver on core {} expected to receive {} packets, received {}",
            this->logical_core_,
            num_expected_packets,
            data[TT_FABRIC_WORD_CNT_INDEX]);
        return false;
    }

    return pass;
}

// ====================================
// TestSync Implementation
// ====================================

TestSync::TestSync(
    tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src) :
    TestWorker(logical_core, test_device_ptr, kernel_src) {
    // TODO: init mem map?
}

void TestSync::add_config(TestTrafficSyncConfig sync_config) {
    const auto& sender_config = sync_config.sender_config;

    // Multicast sync configs should always have hops specified (multicast pattern)
    TT_FATAL(sender_config.hops.has_value(), "Sync config on core {} should have hops specified", this->logical_core_);

    std::vector<RoutingDirection> outgoing_directions;
    if (sender_config.parameters.chip_send_type == ChipSendType::CHIP_MULTICAST &&
        sender_config.parameters.is_2D_routing_enabled) {
        outgoing_directions =
            mcast_outgoing_directions(this->test_device_ptr_->get_node_id(), sender_config.hops.value());
    } else {
        outgoing_directions.push_back(this->test_device_ptr_->get_forwarding_direction(sender_config.hops.value()));
    }

    // Use common helper to register sync fabric connection
    std::vector<ConnectionKey> fabric_connection_keys;
    fabric_connection_keys.reserve(outgoing_directions.size());
    for (const auto direction : outgoing_directions) {
        fabric_connection_keys.push_back(this->test_device_ptr_->register_fabric_connection(
            this->logical_core_,
            TestWorkerType::SYNC,
            this->test_device_ptr_->get_sync_connection_manager(),
            direction,
            sender_config.link_id));
    }

    this->configs_.emplace_back(std::move(sync_config), std::move(fabric_connection_keys));
}

bool TestSync::validate_results(std::vector<uint32_t>& /*data*/) const {
    // no-op for now
    return true;
}

// ====================================
// TestMux Implementation
// ====================================

TestMux::TestMux(
    tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src) :
    TestWorker(logical_core, test_device_ptr, kernel_src) {}

void TestMux::set_config(FabricMuxConfig* mux_config, ConnectionKey connection_key, FabricNodeId next_hop_dst) {
    TT_FATAL(config_ == nullptr, "Mux config already set for core {}", logical_core_);
    config_ = mux_config;
    connection_key_ = connection_key;
    next_hop_dst_ = next_hop_dst;
}

// ====================================
// TestDevice Implementation
// ====================================

TestDevice::TestDevice(
    const MeshCoordinate& coord,
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    std::shared_ptr<IDeviceInfoProvider> device_info_provider,
    std::shared_ptr<IRouteManager> route_manager,
    const SenderMemoryMap* sender_memory_map,
    const ReceiverMemoryMap* receiver_memory_map) :
    coord_(coord),
    device_info_provider_(std::move(device_info_provider)),
    route_manager_(std::move(route_manager)),
    sender_memory_map_(sender_memory_map),
    receiver_memory_map_(receiver_memory_map),
    program_handle_(tt::tt_metal::CreateProgram(mesh_device)) {
    fabric_node_id_ = device_info_provider_->get_fabric_node_id(coord);
}

tt::tt_metal::Program& TestDevice::get_program_handle() { return this->program_handle_; }

const FabricNodeId& TestDevice::get_node_id() const { return this->fabric_node_id_; }

void TestDevice::add_worker(TestWorkerType worker_type, tt::tt_metal::CoreCoord logical_core) {
    auto core_already_occupied = [this](TestWorkerType worker_type, tt::tt_metal::CoreCoord logical_core) {
        switch (worker_type) {
            case TestWorkerType::SENDER: return senders_.contains(logical_core) || stimuli_.contains(logical_core);
            case TestWorkerType::RECEIVER: return receivers_.contains(logical_core);
            case TestWorkerType::SYNC: return sync_workers_.contains(logical_core);
            case TestWorkerType::MUX: return muxes_.contains(logical_core);
            // A stimulus kernel takes a sender core, so the two kinds cannot share one.
            case TestWorkerType::STIMULUS: return stimuli_.contains(logical_core) || senders_.contains(logical_core);
            default: TT_FATAL(false, "Invalid worker type: {}", static_cast<int>(worker_type));
        }
    };

    TT_FATAL(
        !core_already_occupied(worker_type, logical_core),
        "On node: {}, trying to add a worker type {} to an already occupied core: {}",
        this->fabric_node_id_,
        static_cast<int>(worker_type),
        logical_core);

    switch (worker_type) {
        case TestWorkerType::SENDER:
            senders_.emplace(logical_core, TestSender(logical_core, this, default_sender_kernel_src));
            break;
        case TestWorkerType::RECEIVER:
            receivers_.emplace(logical_core, TestReceiver(logical_core, this, default_receiver_kernel_src));
            break;
        case TestWorkerType::SYNC:
            sync_workers_.emplace(logical_core, TestSync(logical_core, this, default_sync_kernel_src));
            break;
        case TestWorkerType::MUX:
            muxes_.emplace(logical_core, TestMux(logical_core, this, default_mux_kernel_src));
            break;
        case TestWorkerType::STIMULUS:
            stimuli_.emplace(logical_core, TestStimulus(logical_core, this, default_stimulus_kernel_src));
            break;
        default: TT_FATAL(false, "Invalid worker type: {}", static_cast<int>(worker_type));
    }
}

ConnectionKey TestDevice::register_fabric_connection(
    tt::tt_metal::CoreCoord logical_core,
    TestWorkerType worker_type,
    FabricConnectionManager& connection_mgr,
    RoutingDirection outgoing_direction,
    uint32_t link_idx,
    uint8_t vc_id) {
    const auto& cp = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto candidate_eth_chans =
        cp.get_active_fabric_eth_channels_in_direction(fabric_node_id_, outgoing_direction);
    TT_FATAL(
        !candidate_eth_chans.empty(),
        "No active fabric eth channels in direction {} from node {}",
        static_cast<int>(outgoing_direction),
        this->fabric_node_id_);

    TT_FATAL(
        link_idx < candidate_eth_chans.size(),
        "On node {}, link_idx={} out of range for direction {} with {} active eth channel(s)",
        this->fabric_node_id_,
        link_idx,
        static_cast<int>(outgoing_direction),
        candidate_eth_chans.size());
    const chan_id_t eth_chan = candidate_eth_chans[link_idx];

    const FabricNodeId next_hop_dst = cp.get_connected_mesh_chip_chan_ids(fabric_node_id_, eth_chan).first;

    ConnectionKey connection_key{outgoing_direction, link_idx, vc_id, eth_chan};
    auto registered_keys = connection_mgr.get_connection_keys_for_core(logical_core, worker_type);

    if (std::find(registered_keys.begin(), registered_keys.end(), connection_key) != registered_keys.end()) {
        return connection_key;
    }

    connection_mgr.register_client(logical_core, worker_type, connection_key, next_hop_dst);

    log_debug(
        tt::LogTest,
        "Worker type {} core {} registered with connection_manager: direction={}, link_idx={}, vc={}, "
        "eth_chan={}, next_hop={}",
        static_cast<int>(worker_type),
        logical_core,
        static_cast<int>(outgoing_direction),
        link_idx,
        static_cast<uint32_t>(vc_id),
        static_cast<uint32_t>(eth_chan),
        next_hop_dst);

    return connection_key;
}

void TestDevice::add_sender_traffic_config(tt::tt_metal::CoreCoord logical_core, TestTrafficSenderConfig config) {
    if (!this->senders_.contains(logical_core)) {
        this->add_worker(TestWorkerType::SENDER, logical_core);
    }

    this->senders_.at(logical_core).add_config(std::move(config));
}

void TestDevice::set_sender_stream(tt::tt_metal::CoreCoord logical_core, const StreamProgram& stream) {
    TT_FATAL(this->senders_.contains(logical_core), "Stream set for core {} before its traffic configs", logical_core);
    auto& sender = this->senders_.at(logical_core);
    TT_FATAL(!sender.stream_.has_value(), "Core {} already carries a stream", logical_core);
    TT_FATAL(
        sender.configs_.size() == stream.counts.size(),
        "Core {} has {} traffic configs but its stream has {} segments; a stream sender's core can't be shared",
        logical_core,
        sender.configs_.size(),
        stream.counts.size());
    TT_FATAL(
        stream.idle_after.empty() || stream.idle_after.size() == stream.counts.size(),
        "Core {}: stream has {} idle entries for {} segments",
        logical_core,
        stream.idle_after.size(),
        stream.counts.size());
    // The stream loop drives one router connection, so every segment (each may set its own flow) must leave
    // through the same one.
    const auto& configs = sender.get_configs();
    for (const auto& [config, keys] : configs) {
        TT_FATAL(
            keys.size() == 1 && keys == configs.front().second,
            "Core {}: a stream's segments must all leave through one router (same direction and link); a segment's "
            "flow needs {} connection(s), not the first segment's",
            logical_core,
            keys.size());
    }
    sender.stream_ = stream;
}

void TestDevice::add_sender_sync_config(tt::tt_metal::CoreCoord logical_core, TestTrafficSyncConfig sync_config) {
    if (!this->sync_workers_.contains(logical_core)) {
        this->add_worker(TestWorkerType::SYNC, logical_core);
    }

    this->sync_workers_.at(logical_core).add_config(std::move(sync_config));
}

uint32_t TestDevice::add_receiver_traffic_config(
    tt::tt_metal::CoreCoord logical_core, const TestTrafficReceiverConfig& config) {
    if (!this->receivers_.contains(logical_core)) {
        this->add_worker(TestWorkerType::RECEIVER, logical_core);
    }

    auto& receiver = this->receivers_.at(logical_core);
    receiver.add_config(config);
    return static_cast<uint32_t>(receiver.configs_.size() - 1);
}

uint32_t TestDevice::add_stimulus_flow(tt::tt_metal::CoreCoord logical_core, const TestStimulusFlowConfig& config) {
    if (!this->stimuli_.contains(logical_core)) {
        this->add_worker(TestWorkerType::STIMULUS, logical_core);
    }
    TestStimulus& stimulus = this->stimuli_.at(logical_core);
    // exp 09: a Tensix-posted flow takes the core to itself and runs the poster kernel instead of the stimulus kernel.
    const auto is_tensix_posted = [](const TestStimulusFlowConfig& c) {
        return c.schedule.has_value() && c.schedule->poster == RdmaPoster::Tensix;
    };
    TT_FATAL(
        stimulus.flows_.empty() || (!is_tensix_posted(config) &&
                                    std::none_of(stimulus.flows_.begin(), stimulus.flows_.end(), is_tensix_posted)),
        "Core {} on {}: a Tensix-posted host_rdma flow needs a sender core of its own",
        logical_core.str(),
        this->fabric_node_id_);
    if (is_tensix_posted(config)) {
        stimulus.set_kernel_src(default_rdma_poster_kernel_src);
    }
    return stimulus.add_flow(config);
}

StimulusFlowLayout TestDevice::get_stimulus_flow_layout(tt::tt_metal::CoreCoord logical_core, uint32_t flow_idx) const {
    return this->stimuli_.at(logical_core).flow_layout(flow_idx);
}

void TestDevice::add_mux_worker_config(
    tt::tt_metal::CoreCoord logical_core,
    FabricMuxConfig* mux_config,
    ConnectionKey connection_key,
    FabricNodeId next_hop_dst) {
    if (!this->muxes_.contains(logical_core)) {
        this->add_worker(TestWorkerType::MUX, logical_core);
    }

    this->muxes_.at(logical_core).set_config(mux_config, connection_key, next_hop_dst);
}

void TestDevice::create_kernels() {
    log_debug(tt::LogTest, "creating kernels on node: {}", fabric_node_id_);

    // Create local allocator for on-demand mux core allocation
    LocalDeviceCoreAllocator local_alloc(std::move(pristine_cores_));

    {
        perf_breakdown::ScopedDetail phase("sub_ck_conn");
        // Process fabric connections to determine mux requirements and assign channels
        connection_manager_.process(local_alloc, this, device_info_provider_);

        // Process sync connections separately if not using unified connection manager
        if (!use_unified_connection_manager_) {
            sync_connection_manager_.process(local_alloc, this, device_info_provider_);
        }
    }

    // Plan connections, then set up every core: circular buffers, their L1 buffers and local-args writes happen now,
    // while each kernel's cores and runtime args are collected and the kernels themselves are created at the end.

    {
        perf_breakdown::ScopedDetail phase("sub_ck_mux");
        this->create_mux_kernels();
    }

    if (global_sync_) {
        perf_breakdown::ScopedDetail phase("sub_ck_sync");
        this->create_sync_kernel();
    }

    if (latency_sender_.has_value()) {
        const auto& setup = latency_sender_.value();
        this->create_latency_sender_kernel(
            setup.core,
            setup.responder_node,
            setup.payload_size,
            setup.num_samples,
            setup.noc_send_type,
            setup.responder_virtual_core);
    } else if (latency_responder_.has_value()) {
        const auto& setup = latency_responder_.value();
        this->create_latency_responder_kernel(
            setup.core,
            setup.sender_node,
            setup.payload_size,
            setup.num_samples,
            setup.noc_send_type,
            setup.sender_send_buffer_address,
            setup.sender_receive_buffer_address,
            setup.sender_virtual_core);
    } else {
        {
            perf_breakdown::ScopedDetail phase("sub_ck_sender");
            this->create_sender_kernels();
        }
        {
            perf_breakdown::ScopedDetail phase("sub_ck_receiver");
            this->create_receiver_kernels();
        }
        this->create_stimulus_kernels();
    }

    // Create the collected kernels: one per shared kernel key, over all of that key's cores
    perf_breakdown::ScopedDetail phase("sub_ck_shared");
    this->create_shared_kernels();
}

void TestDevice::add_shared_kernel_core(
    SharedKernelKey key, tt::tt_metal::CoreCoord core, std::vector<uint32_t> rt_args) {
    shared_kernel_cores_[std::move(key)].emplace_back(core, std::move(rt_args));
}

void TestDevice::create_shared_kernels() {
    for (auto& [key, cores] : shared_kernel_cores_) {
        std::set<tt::tt_metal::CoreRange> ranges;
        for (const auto& [core, _] : cores) {
            ranges.insert(tt::tt_metal::CoreRange(core));
        }
        const auto core_ranges = tt::tt_metal::CoreRangeSet(ranges).merge_ranges();
        std::optional<perf_breakdown::ScopedDetail> kernel_phase(std::in_place, "sub_ck_create_kernel");
        const auto kernel_handle =
            key.compute ? tt::tt_metal::CreateKernel(
                              program_handle_,
                              key.src,
                              core_ranges,
                              tt::tt_metal::ComputeConfig{
                                  .fp32_dest_acc_en = true, .compile_args = key.ct_args, .defines = key.defines})
                        : tt::tt_metal::CreateKernel(
                              program_handle_,
                              key.src,
                              core_ranges,
                              tt::tt_metal::DataMovementConfig{
                                  .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                                  .noc = key.noc,
                                  .compile_args = key.ct_args,
                                  .defines = key.defines,
                                  .opt_level = tt::tt_metal::KernelBuildOptLevel::O3});
        kernel_phase.reset();
        perf_breakdown::ScopedDetail rt_args_phase("sub_ck_rt_args");
        for (const auto& [core, rt_args] : cores) {
            // Data movement kernels always got runtime args; the payload verifier has none.
            if (!key.compute || !rt_args.empty()) {
                tt::tt_metal::SetRuntimeArgs(program_handle_, kernel_handle, core, rt_args);
            }
        }
    }
    shared_kernel_cores_.clear();
}

void TestDevice::create_mux_kernels() {
    for (const auto& [mux_core, mux_worker] : muxes_) {
        auto* mux_config = mux_worker.config_;
        const auto& connection_key = mux_worker.connection_key_;

        // Use the per-connection first-hop neighbor recorded at registration time.
        // For Z links this resolves to the actual peer chip on the other end of the eth
        // chan; for NESW it is the (unique) per-direction neighbor.
        const auto& dst_node_id = mux_worker.next_hop_dst_;

        auto mux_ct_args = mux_config->get_fabric_mux_compile_time_args();
        auto mux_rt_args = mux_config->get_fabric_mux_run_time_args(
            device_info_provider_->get_mesh_device(),
            fabric_node_id_,
            dst_node_id,
            connection_key.link_idx,
            program_handle_,
            mux_core);

        mux_worker.create_kernel(
            coord_,
            mux_ct_args,
            mux_rt_args,
            {},  // no local args
            {},  // no local args address
            {},  // no local args capacity
            {}   // no addresses and size to clear
        );

        log_debug(tt::LogTest, "created mux kernel on core: {}", mux_core);
    }
}

void TestDevice::create_sync_kernel() {
    log_debug(tt::LogTest, "creating sync kernel on node: {}", fabric_node_id_);

    // TODO: fetch these dynamically
    const bool is_2D_routing_enabled = this->device_info_provider_->is_2D_routing_enabled();

    // Assuming single sync core per device for now
    TT_FATAL(
        sync_workers_.size() == 1,
        "Currently expecting exactly one sync core per device, got {}",
        sync_workers_.size());

    auto& [sync_core, sync_worker] = *sync_workers_.begin();

    const auto& sync_connection_manager = get_sync_connection_manager();

    size_t num_sync_connections =
        sync_connection_manager.get_connection_count_for_core(sync_core, TestWorkerType::SYNC);

    // Check if sync core has mux connections
    bool has_mux_connections = sync_connection_manager.is_mux_client(sync_core);
    uint32_t num_muxes_to_terminate = sync_connection_manager.get_num_muxes_to_terminate();

    // If the test is using the NeighborExchange topology, synchronization must use unicast packets
    const auto topology = this->device_info_provider_->get_fabric_topology();
    bool use_unicast_sync_packets = (topology == tt::tt_fabric::Topology::NeighborExchange);

    // Compile-time args
    std::vector<uint32_t> ct_args = {
        is_2D_routing_enabled,
        (uint32_t)num_sync_connections,                      /* num sync fabric connections */
        static_cast<uint32_t>(senders_.size() + 1),          /* num local sync cores (all senders + sync core) */
        sender_memory_map_->common.get_kernel_config_size(), /* kernel config buffer size */
        has_mux_connections ? 1u : 0u,                       /* HAS_MUX_CONNECTIONS */
        num_muxes_to_terminate,                              /* NUM_MUXES_TO_TERMINATE */
        use_unicast_sync_packets,                            /* USE_UNICAST_SYNC_PACKETS */
        static_cast<uint32_t>(sync_worker.configs_.size())   /* NUM_SYNC_CONFIGS */
    };

    // Runtime args: memory map args, then sync fabric connection args
    std::vector<uint32_t> rt_args = sender_memory_map_->get_memory_map_args();

    auto sync_connection_args = sync_connection_manager.generate_connection_args_for_core(
        sync_core, TestWorkerType::SYNC, device_info_provider_, fabric_node_id_, program_handle_);
    rt_args.insert(rt_args.end(), sync_connection_args.begin(), sync_connection_args.end());

    // Local args (all the rest go to local args buffer)
    std::vector<uint32_t> local_args;

    // Push in sync val first before pushing in rest of sync args
    // All sync configs for a device have been assigned the same sync val in
    // tt_fabric_test_context.hpp:process_traffic_config So we can just use the first sync config to get the sync val
    TT_FATAL(!sync_worker.configs_.empty(), "No sync configs found for core {}", sync_core.str());
    const auto& sync_val = sync_worker.configs_.front().first.sync_val;
    local_args.push_back(sync_val);

    for (const auto& [sync_config, connection_keys] : sync_worker.configs_) {
        TT_FATAL(
            !connection_keys.empty() && connection_keys.size() <= MAX_MCAST_INJECTIONS,
            "Sync config on core {} claims {} connections, outside the 1..{} the sync kernel sizes for",
            sync_core,
            connection_keys.size(),
            MAX_MCAST_INJECTIONS);
        local_args.push_back(static_cast<uint32_t>(connection_keys.size()));
        for (const auto& connection_key : connection_keys) {
            uint32_t array_idx = sync_connection_manager.get_connection_array_index_for_key(
                sync_core, TestWorkerType::SYNC, connection_key);
            TT_FATAL(
                array_idx != UINT32_MAX, "Failed to find connection array index for sync config on core {}", sync_core);
            local_args.push_back(array_idx);
        }
    }

    // Add sync routing args for each sync config
    for (const auto& [sync_config, _] : sync_worker.configs_) {
        const auto& sender_config = sync_config.sender_config;
        auto sync_traffic_args = sender_config.get_args(true /* is_sync_config */);
        local_args.insert(local_args.end(), sync_traffic_args.begin(), sync_traffic_args.end());
    }

    // Local sync args
    uint32_t local_sync_val = static_cast<uint32_t>(senders_.size() + 1);  // Expected sync value
    local_args.push_back(sender_memory_map_->get_local_sync_address());
    local_args.push_back(local_sync_val);

    // Add sync core's own NOC encoding first
    uint32_t sync_core_noc_encoding = this->device_info_provider_->get_worker_noc_encoding(sync_core);
    local_args.push_back(sync_core_noc_encoding);

    // Add other sender core coordinates for local sync
    for (const auto& [sender_core, _] : this->senders_) {
        uint32_t sender_noc_encoding = this->device_info_provider_->get_worker_noc_encoding(sender_core);
        local_args.push_back(sender_noc_encoding);
    }

    // Add mux termination local args (empty vector if not a mux client)
    auto mux_termination_local_args =
        sync_connection_manager.generate_mux_termination_local_args_for_core(sync_core, device_info_provider_);
    local_args.insert(local_args.end(), mux_termination_local_args.begin(), mux_termination_local_args.end());

    // Start release word, set by the host once every receiver is running (TestContext::launch_programs)
    local_args.push_back(sender_memory_map_->get_sync_start_release_address());

    std::vector<std::pair<size_t, size_t>> addresses_and_size_to_clear;

    // Only clear result buffer from host if progress monitoring is enabled
    if (progress_monitoring_enabled_) {
        addresses_and_size_to_clear.push_back(
            {sender_memory_map_->get_result_buffer_address(), sender_memory_map_->get_result_buffer_size()});
    }

    // Also clears the start release and the receivers-ready count
    addresses_and_size_to_clear.push_back(
        {sender_memory_map_->get_global_sync_address(), sender_memory_map_->get_global_sync_region_size()});
    addresses_and_size_to_clear.push_back(
        {sender_memory_map_->get_local_sync_address(), sender_memory_map_->get_local_sync_region_size()});

    // clear out mux termination sync address (if mux connections are present)
    if (!mux_termination_local_args.empty()) {
        addresses_and_size_to_clear.push_back(
            {sender_memory_map_->get_mux_termination_sync_address(),
             sender_memory_map_->get_mux_termination_sync_size()});
    }

    // create sync kernel with local args
    sync_worker.create_kernel(
        coord_,
        ct_args,
        rt_args,
        local_args,
        sender_memory_map_->get_local_args_address(),
        sender_memory_map_->get_local_args_size(),
        addresses_and_size_to_clear);
    log_debug(tt::LogTest, "created sync kernel on core: {}", sync_core);
}

void TestDevice::create_sender_kernels() {
    // Unified sender kernel creation - handles both fabric and mux connections based on per-pattern flow control
    const bool is_2D_routing_enabled = this->device_info_provider_->is_2D_routing_enabled();
    uint32_t num_local_sync_cores = static_cast<uint32_t>(this->senders_.size()) + 1;

    TT_FATAL(sender_memory_map_ != nullptr, "Sender memory map is required for creating sender kernels");
    TT_FATAL(sender_memory_map_->is_valid(), "Sender memory map is invalid");

    // Sender cores without a payload generator get a placeholder payload CB, so a sender kernel builds the same
    // whether or not its core has one. Benchmark mode generates no payloads, so no core there has the CB.
    const bool sfpu_placeholders = !benchmark_mode_;
    std::vector<tt::tt_metal::CoreCoord> placeholder_cores;
    sfpu_coverage_.sender_configs = 0;
    sfpu_coverage_.generated = 0;

    for (const auto& [core, sender] : this->senders_) {
        // Get connection count and generate all connection args via FabricConnectionManager
        size_t num_connections = connection_manager_.get_connection_count_for_core(core, TestWorkerType::SENDER);

        // Fail on the host with core context instead of a kernel static_assert.
        const size_t max_connections_per_core = device_info_provider_->get_max_connections_per_device();
        TT_FATAL(
            num_connections <= max_connections_per_core,
            "Sender core {} on {} needs {} fabric connections but the kernel holds at most {}. Spread the "
            "traffic configs over more cores.",
            core.str(),
            fabric_node_id_,
            num_connections,
            max_connections_per_core);

        // Check if this core has mux connections
        bool has_mux_connections = connection_manager_.is_mux_client(core);
        uint32_t num_muxes_to_terminate = connection_manager_.get_num_muxes_to_terminate();

        if (sender.stream_.has_value()) {
            TT_FATAL(
                num_connections == 1,
                "Stream sender core {} on {} needs {} fabric connections; a stream feeds one router",
                core.str(),
                fabric_node_id_,
                num_connections);
            // Backstop for validate_test: the benchmark stream path drives the router adapter directly.
            TT_FATAL(
                !(benchmark_mode_ && has_mux_connections),
                "Stream sender core {} on {} is a mux client, which the benchmark stream path doesn't support",
                core.str(),
                fabric_node_id_);
        }

        // All configs on a core must share the same vc_id: the kernel is compiled with a single
        // VC_ID template arg and all EDM connection runtime args are interpreted using that adapter
        // type. Mixing VC0 and VC2 configs on the same core would silently corrupt connection parsing.
        const uint8_t first_vc_id =
            sender.configs_.empty() ? default_worker_vc_id : sender.configs_.front().first.vc_id;
        for (const auto& [config, _] : sender.configs_) {
            TT_FATAL(
                config.vc_id == first_vc_id,
                "All sender configs on a core must use the same vc_id, but found vc_id={} and vc_id={} on the same "
                "core. "
                "Split configs onto separate cores to mix VCs.",
                first_vc_id,
                config.vc_id);
        }
        uint8_t sender_vc_id = first_vc_id;

        // D1 (experiment 07): bit 0, the stream has a monitored segment; bit 1, the stream is gated.
        const uint32_t stream_d1_flags =
            !sender.stream_.has_value()
                ? 0u
                : (sender.stream_->monitor_segment.has_value() ? 1u : 0u) | (sender.stream_->gate_block > 0 ? 2u : 0u);

        // Compile-time args (FLOW_CONTROL_ENABLED removed - now handled per-traffic-config)
        std::vector<uint32_t> ct_args = {
            is_2D_routing_enabled,
            (uint32_t)num_connections,                           /* num connections (from FabricConnectionManager) */
            sender.configs_.size(),                              /* num traffic configs */
            (uint32_t)benchmark_mode_,                           /* benchmark mode */
            (uint32_t)global_sync_,                              /* line sync enabled */
            num_local_sync_cores,                                /* num local sync cores */
            sender_memory_map_->common.get_kernel_config_size(), /* kernel config buffer size */
            has_mux_connections ? 1u : 0u,                       /* HAS_MUX_CONNECTIONS */
            num_muxes_to_terminate,                              /* NUM_MUXES_TO_TERMINATE */
            sender_vc_id,                                        /* VC_ID */
            !sender.stream_.has_value()          ? 0u            /* STREAM_MODE: 0 none, 1 stream, */
            : sender.stream_->lap_period > 0     ? 3u            /* 2 stream with idle segments, */
            : sender.stream_->idle_after.empty() ? 1u            /* 3 paced stream (idle + lap grid) */
                                                 : 2u,
            stream_d1_flags}; /* STREAM_D1_FLAGS */

        // Runtime args with connection type information
        std::vector<uint32_t> rt_args = sender_memory_map_->get_memory_map_args();
        const size_t highest_usable_address_arg_idx = rt_args.size() - 1;  // last memory map arg

        check_sender_payload_buffers_fit(sender, *sender_memory_map_);

        // Per config: true when its payloads come from the core's compute engine (sfpu_payload_configs), false when
        // this kernel fills them. Passed as a runtime flag, so the kernel build doesn't depend on the choice.
        const std::vector<bool> sfpu_configs = sfpu_payload_configs(sender, benchmark_mode_, *sender_memory_map_);
        sfpu_coverage_.sender_configs += sfpu_configs.size();
        sfpu_coverage_.generated += std::count(sfpu_configs.begin(), sfpu_configs.end(), true);
        if (std::find(sfpu_configs.begin(), sfpu_configs.end(), true) != sfpu_configs.end()) {
            rt_args[highest_usable_address_arg_idx] = create_sfpu_payload_generator(core, sender, sfpu_configs);
        } else if (sfpu_placeholders) {
            placeholder_cores.push_back(core);
        }
        std::map<std::string, std::string> sender_defines;
        if (const uint32_t corrupt_mode = perf_breakdown::corrupt_payload(); corrupt_mode != 0) {
            sender_defines["FABRIC_TEST_CORRUPT_PAYLOAD"] = std::to_string(corrupt_mode);
        }

        // Add all connection args via FabricConnectionManager
        auto connection_args = connection_manager_.generate_connection_args_for_core(
            core, TestWorkerType::SENDER, device_info_provider_, fabric_node_id_, program_handle_);
        rt_args.insert(rt_args.end(), connection_args.begin(), connection_args.end());

        // Local args for traffic configs (existing logic)
        std::vector<uint32_t> local_args;

        // Add local sync args FIRST (parsed first by kernel)
        if (global_sync_) {
            // Add local sync configuration args (same as sync core, but no global sync)
            uint32_t local_sync_val =
                static_cast<uint32_t>(senders_.size() + 1);  // Expected sync value (all senders + sync core)
            local_args.push_back(sender_memory_map_->get_local_sync_address());
            local_args.push_back(local_sync_val);

            // Add sync core's NOC encoding (the master for local sync)
            uint32_t sync_core_noc_encoding = this->device_info_provider_->get_worker_noc_encoding(sync_core_coord_);
            local_args.push_back(sync_core_noc_encoding);

            // Add other sender core coordinates for local sync
            for (const auto& [sender_core, _] : this->senders_) {
                uint32_t sender_noc_encoding = this->device_info_provider_->get_worker_noc_encoding(sender_core);
                local_args.push_back(sender_noc_encoding);
            }
        }

        // Add traffic config connection mapping after sync args.
        for (const auto& [config, connection_keys] : sender.configs_) {
            TT_FATAL(!connection_keys.empty(), "Traffic config on core {} has no fabric connection", core.str());
            local_args.push_back(static_cast<uint32_t>(connection_keys.size()));
            for (const auto& connection_key : connection_keys) {
                uint32_t array_idx = connection_manager_.get_connection_array_index_for_key(
                    core, TestWorkerType::SENDER, connection_key);
                TT_FATAL(
                    array_idx < num_connections,
                    "Connection array idx should be < num_connections. Got idx {}, num_connections {}",
                    array_idx,
                    num_connections);
                local_args.push_back(array_idx);
            }
        }

        // Add sender traffic config args (including credit management info)
        for (size_t i = 0; i < sender.configs_.size(); i++) {
            auto traffic_config_args = sender.configs_[i].first.get_args(false /* is_sync_config */, sfpu_configs[i]);
            local_args.insert(local_args.end(), traffic_config_args.begin(), traffic_config_args.end());
        }

        // Stream program: lap count, then packets per lap for each traffic config in order, then (idle segments
        // only) the cycles to wait after each traffic config's packets.
        if (sender.stream_.has_value()) {
            local_args.push_back(sender.stream_->repeat);
            local_args.insert(local_args.end(), sender.stream_->counts.begin(), sender.stream_->counts.end());
            local_args.insert(local_args.end(), sender.stream_->idle_after.begin(), sender.stream_->idle_after.end());
            if (sender.stream_->lap_period > 0) {
                local_args.push_back(sender.stream_->lap_period);
                local_args.push_back(sender.stream_->lead_idle);
            }
            // Waited once before the first lap, outside the timed loop.
            local_args.push_back(sender.stream_->start_delay);
            // D1 (experiment 07): the monitored segment, then the gate's block length.
            if (sender.stream_->monitor_segment.has_value()) {
                TT_FATAL(benchmark_mode_, "Core {}: delivery monitoring runs in benchmark mode only", core);
                TT_FATAL(
                    2 * sender.stream_->repeat <= DLOG_DATA_CAPACITY,
                    "Core {}: a monitored stream stamps 2 words per lap; {} laps exceed the {} words of stamp space",
                    core,
                    sender.stream_->repeat,
                    DLOG_DATA_CAPACITY);
                local_args.push_back(sender.stream_->monitor_segment.value());
            }
            if (sender.stream_->gate_block > 0) {
                local_args.push_back(sender.stream_->gate_block);
            }
        }

        // Add mux termination local args (empty vector if not a mux client)
        auto mux_termination_local_args =
            connection_manager_.generate_mux_termination_local_args_for_core(core, device_info_provider_);
        local_args.insert(local_args.end(), mux_termination_local_args.begin(), mux_termination_local_args.end());

        std::vector<std::pair<size_t, size_t>> addresses_and_size_to_clear;

        // Only clear result buffer from host if progress monitoring is enabled
        if (progress_monitoring_enabled_) {
            sender_memory_map_->common.validate_per_config_capacity(static_cast<uint8_t>(sender.configs_.size()));
            addresses_and_size_to_clear.push_back(
                {sender_memory_map_->get_result_buffer_address(), sender_memory_map_->get_result_buffer_size()});
        }

        // A paced stream's lap beacon (exp 09): a host_rdma poster may read it before this kernel clears its result
        // buffer, so the host zeroes it before launch; otherwise it would still hold the previous test's lap count.
        if (sender.stream_.has_value() && sender.stream_->lap_period > 0) {
            addresses_and_size_to_clear.push_back(
                {sender_memory_map_->get_result_buffer_address() + (LAP_HIST_BASE_WORD_INDEX * sizeof(uint32_t)),
                 LAP_HIST_HEADER_WORDS * sizeof(uint32_t)});
        }

        // clear out local sync address (if line sync is enabled)
        if (global_sync_) {
            addresses_and_size_to_clear.push_back(
                {sender_memory_map_->get_local_sync_address(), sender_memory_map_->get_local_sync_region_size()});
        }

        // clear out mux termination sync address (if mux connections are present)
        if (!mux_termination_local_args.empty()) {
            addresses_and_size_to_clear.push_back(
                {sender_memory_map_->get_mux_termination_sync_address(),
                 sender_memory_map_->get_mux_termination_sync_size()});
        }

        tt::tt_metal::NOC noc_id = tt::tt_metal::NOC::RISCV_0_default;
        // Each sender will have the same NOC used for every pattern when parsing, take the one defined in the first
        // config
        if (sender.configs_[0].first.noc_id.has_value()) {
            noc_id = sender.configs_[0].first.noc_id.value();
        }

        sender.create_kernel(
            coord_,
            ct_args,
            rt_args,
            local_args,
            sender_memory_map_->get_local_args_address(),
            sender_memory_map_->get_local_args_size(),
            addresses_and_size_to_clear,
            noc_id,
            sender_defines);

        log_debug(tt::LogTest, "Created sender kernel on core {}", core);
    }

    if (!placeholder_cores.empty()) {
        create_sfpu_placeholder_cbs(
            placeholder_cores,
            sender_memory_map_->get_result_buffer_address(),
            {{SFPU_PAYLOAD_CB_INDEX, tt::DataFormat::Int32}});
    }
}

uint32_t TestDevice::create_sfpu_payload_generator(
    const tt::tt_metal::CoreCoord& core, const TestSender& sender, const std::vector<bool>& sfpu_configs) {
    perf_breakdown::ScopedDetail phase("sub_ck_sfpu_gen");
    // The ring sits at the top of the sender's L1 region; the sender's highest usable address is lowered to its base
    // so the sender's own buffers stay below it. A page holds the largest generated payload's tiles.
    uint32_t page_tiles = 0;
    for (size_t i = 0; i < sender.configs_.size(); i++) {
        if (sfpu_configs[i]) {
            page_tiles =
                std::max(page_tiles, sfpu_payload_tiles(sender.configs_[i].first.parameters.payload_size_bytes));
        }
    }
    const uint32_t page_bytes = page_tiles * SFPU_TILE_BYTES;
    const uint32_t ring_bytes = sfpu_payload_ring_pages() * page_bytes;
    const uint32_t ring_base = sfpu_payload_ring_base(*sender_memory_map_, page_tiles);

    const auto* fixture = dynamic_cast<const TestFixture*>(this->device_info_provider_.get());
    TT_FATAL(fixture != nullptr, "Failed to cast device_info_provider to TestFixture");

    // Get the sfpu payload generator's ring buffer
    auto ring_buffer = [&] {
        perf_breakdown::ScopedDetail buf_phase("sub_ck_sfpu_bufs");
        return fixture->create_mesh_buffer_helper({core}, ring_base, ring_bytes);
    }();
    auto* device_ring_buffer = ring_buffer->get_device_buffer(coord_);
    sfpu_payload_buffers_.push_back(std::move(ring_buffer));

    // Create the circular buffer and place it over the ring buffer
    tt::tt_metal::CircularBufferConfig ring_config(ring_bytes, {{SFPU_PAYLOAD_CB_INDEX, tt::DataFormat::Int32}});
    ring_config.set_page_size(SFPU_PAYLOAD_CB_INDEX, page_bytes);
    ring_config.set_globally_allocated_address(*device_ring_buffer);
    tt::tt_metal::CreateCircularBuffer(program_handle_, core, ring_config);

    // The number of configs, then per config its initial seed, the number of pages to generate (0 when the sender fills
    // the config's payloads itself, or it has none) and the tiles of each.
    std::vector<uint32_t> rt_args;
    rt_args.reserve(1 + 3 * sender.configs_.size());
    rt_args.push_back(static_cast<uint32_t>(sender.configs_.size()));
    for (size_t i = 0; i < sender.configs_.size(); i++) {
        const auto& config = sender.configs_[i].first;
        rt_args.push_back(config.parameters.seed);
        rt_args.push_back(sfpu_configs[i] ? config.parameters.num_packets : 0);
        rt_args.push_back(sfpu_payload_tiles(config.parameters.payload_size_bytes));
    }

    const std::vector<uint32_t> gen_ct_args;
    if (perf_breakdown::host_detail()) {
        perf_breakdown::Collector::get().add_kernel_signature(
            this,
            default_payload_gen_kernel_src,
            kernel_signature("compute", default_payload_gen_kernel_src, 0, gen_ct_args, {}));
    }
    add_shared_kernel_core(
        {.src = default_payload_gen_kernel_src, .compute = true, .ct_args = gen_ct_args}, core, std::move(rt_args));

    // One line per generator for post-mortem reads (ttexalens): where the ring and results live, and what the
    // first configs' first pages must hold (word i = seed + i).
    const auto physical_chip_id =
        tt::tt_metal::MetalContext::instance().get_control_plane().get_physical_chip_id_from_fabric_node_id(
            fabric_node_id_);
    std::string first_configs;
    for (size_t i = 0; i < std::min<size_t>(sender.configs_.size(), 3); i++) {
        const auto& config = sender.configs_[i].first;
        first_configs += fmt::format(
            " cfg{}=(seed=0x{:x},bytes={},pkts={},sfpu={},dst_chip={},dst_core={},dst_addr=0x{:x})",
            i,
            config.parameters.seed,
            config.parameters.payload_size_bytes,
            config.parameters.num_packets,
            sfpu_configs[i] ? 1 : 0,
            config.dst_node_ids.empty() ? -1 : static_cast<int>(config.dst_node_ids[0].chip_id),
            config.dst_logical_core.str(),
            config.target_address);
    }
    log_info(
        tt::LogTest,
        "SFPU_DIAG node={} phys_chip={} core={} ring_base=0x{:x} ring_bytes={} result_buf=0x{:x} num_configs={}{}",
        fabric_node_id_,
        physical_chip_id,
        core.str(),
        ring_base,
        ring_bytes,
        sender_memory_map_->get_result_buffer_address(),
        sender.configs_.size(),
        first_configs);
    return ring_base;
}

void TestDevice::create_sfpu_payload_verifier(
    const tt::tt_metal::CoreCoord& core, const TestReceiver& receiver, const std::vector<bool>& sfpu_configs) {
    perf_breakdown::ScopedDetail phase("sub_ck_sfpu_verify");
    const auto* fixture = dynamic_cast<const TestFixture*>(this->device_info_provider_.get());
    TT_FATAL(fixture != nullptr, "Failed to cast device_info_provider to TestFixture");

    // Requests and verdict flags at the top of Tensix L1, above every config's receive ring.
    // Request cb is for the brisc (that is polling for incoming packets) to issue a request to the sfpu verifier. The
    // flag cb is for the sfpu verifier to set a flag when it has verified a packet, where the flag indicates the
    // verififcation result.
    const uint32_t flag_bytes = SFPU_VERIFY_DEPTH * SFPU_TILE_BYTES;
    const uint32_t req_bytes = SFPU_VERIFY_DEPTH * SFPU_VERIFY_REQ_PAGE_BYTES;
    const uint32_t control_base = sfpu_verify_control_base();
    uint32_t rings_end = 0;
    for (const auto& [config, _] : receiver.configs_) {
        rings_end = std::max(rings_end, static_cast<uint32_t>(config.target_address + config.payload_buffer_size));
    }
    TT_FATAL(
        rings_end <= control_base,
        "Receiver core {} rings end at 0x{:x}, above the SFPU verify control region at 0x{:x}",
        core.str(),
        rings_end,
        control_base);

    auto control_buffer = [&] {
        perf_breakdown::ScopedDetail buf_phase("sub_ck_sfpu_bufs");
        return fixture->create_mesh_buffer_helper({core}, control_base, flag_bytes + req_bytes);
    }();
    auto* device_control_buffer = control_buffer->get_device_buffer(coord_);
    sfpu_payload_buffers_.push_back(std::move(control_buffer));

    tt::tt_metal::CircularBufferConfig flag_config(flag_bytes, {{SFPU_VERIFY_FLAG_CB_INDEX, tt::DataFormat::Int32}});
    flag_config.set_page_size(SFPU_VERIFY_FLAG_CB_INDEX, SFPU_TILE_BYTES);
    flag_config.set_globally_allocated_address_and_total_size(*device_control_buffer, flag_bytes, 0);
    tt::tt_metal::CreateCircularBuffer(program_handle_, core, flag_config);

    tt::tt_metal::CircularBufferConfig req_config(req_bytes, {{SFPU_VERIFY_REQ_CB_INDEX, tt::DataFormat::UInt32}});
    req_config.set_page_size(SFPU_VERIFY_REQ_CB_INDEX, SFPU_VERIFY_REQ_PAGE_BYTES);
    req_config.set_globally_allocated_address_and_total_size(*device_control_buffer, req_bytes, flag_bytes);
    tt::tt_metal::CreateCircularBuffer(program_handle_, core, req_config);

    // A data CB per verified config over its receive ring: page = payload, as many pages as whole payloads fit in the
    // ring (the ring wraps when the next payload would not fit), so the CB read pointer follows the ring slots. The
    // other data CBs are placeholders over the first flag page, so every receiver has the same CBs (and kernel builds);
    // no kernel touches them.
    for (size_t i = 0; i < SFPU_VERIFY_MAX_CONFIGS; i++) {
        const uint32_t data_cb = SFPU_VERIFY_DATA_CB_BASE + static_cast<uint32_t>(i);
        if (i >= sfpu_configs.size() || !sfpu_configs[i]) {
            tt::tt_metal::CircularBufferConfig placeholder_config(
                SFPU_TILE_BYTES, {{static_cast<uint8_t>(data_cb), tt::DataFormat::Int32}});
            placeholder_config.set_page_size(data_cb, SFPU_TILE_BYTES);
            placeholder_config.set_globally_allocated_address_and_total_size(
                *device_control_buffer, SFPU_TILE_BYTES, 0);
            tt::tt_metal::CreateCircularBuffer(program_handle_, core, placeholder_config);
            continue;
        }
        const auto& config = receiver.configs_[i].first;
        const uint32_t payload_bytes = config.parameters.payload_size_bytes;
        const uint32_t ring_bytes = (config.payload_buffer_size / payload_bytes) * payload_bytes;
        auto ring_buffer = [&] {
            perf_breakdown::ScopedDetail buf_phase("sub_ck_sfpu_bufs");
            return fixture->create_mesh_buffer_helper({core}, config.target_address, ring_bytes);
        }();
        auto* device_ring_buffer = ring_buffer->get_device_buffer(coord_);
        sfpu_payload_buffers_.push_back(std::move(ring_buffer));

        tt::tt_metal::CircularBufferConfig data_config(
            ring_bytes, {{static_cast<uint8_t>(data_cb), tt::DataFormat::Int32}});
        data_config.set_page_size(data_cb, payload_bytes);
        data_config.set_globally_allocated_address(*device_ring_buffer);
        tt::tt_metal::CreateCircularBuffer(program_handle_, core, data_config);
    }

    const std::vector<uint32_t> verify_ct_args;
    if (perf_breakdown::host_detail()) {
        perf_breakdown::Collector::get().add_kernel_signature(
            this,
            default_payload_verify_kernel_src,
            kernel_signature("compute", default_payload_verify_kernel_src, 0, verify_ct_args, {}));
    }
    add_shared_kernel_core(
        {.src = default_payload_verify_kernel_src, .compute = true, .ct_args = verify_ct_args}, core, {});
}

// Local args per monitored config on a receiver core (D1): counter, increment per lap, laps, stamp offset,
// injected cycles, injection block.
constexpr size_t kMonitorArgsPerConfig = 6;

void TestDevice::create_receiver_kernels() {
    const bool is_2D_routing_enabled = this->device_info_provider_->is_2D_routing_enabled();

    TT_FATAL(receiver_memory_map_ != nullptr, "Receiver memory map is required for creating receiver kernels");
    TT_FATAL(receiver_memory_map_->is_valid(), "Receiver memory map is invalid");

    // Receiver cores without a compute verifier get placeholder verifier CBs, so a receiver kernel builds the same
    // whether or not its core has one. Benchmark mode checks no payloads, so no core there has the CBs.
    const bool sfpu_placeholders = !benchmark_mode_;
    std::vector<tt::tt_metal::CoreCoord> placeholder_cores;
    sfpu_coverage_.receiver_configs = 0;
    sfpu_coverage_.verified = 0;
    // In a sync test every receiver counts itself in this chip's sync core on entry (the start gate,
    // TestContext::launch_programs). A sync test runs one sync kernel on every chip (create_sync_kernel requires it).
    const bool signal_ready = global_sync_ && !receivers_.empty();
    uint32_t sync_core_noc_encoding = 0;
    if (signal_ready) {
        TT_FATAL(
            sync_workers_.size() == 1,
            "Sync test: device {} has receivers but {} sync cores (expected 1)",
            fabric_node_id_,
            sync_workers_.size());
        sync_core_noc_encoding = this->device_info_provider_->get_worker_noc_encoding(sync_workers_.begin()->first);
    }

    for (const auto& [core, receiver] : this->receivers_) {
        // D1 (experiment 07): per monitored config, its counter, increment per lap, laps, stamp offset, and the
        // calibration hold. Stamps are packed from DLOG_DATA_WORD_INDEX in config order (read back the same way).
        std::vector<uint32_t> monitored_args;
        uint32_t stamp_offset = 0;
        for (const auto& [config, _] : receiver.configs_) {
            if (!config.monitor.has_value()) {
                continue;
            }
            const auto& monitor = config.monitor.value();
            TT_FATAL(benchmark_mode_, "Core {}: delivery monitoring runs in benchmark mode only", core);
            TT_FATAL(
                config.atomic_inc_address.has_value() && monitor.laps > 0 &&
                    config.parameters.num_packets % monitor.laps == 0,
                "Core {}: a monitored config needs an atomic counter and a whole number of packets per lap",
                core);
            monitored_args.push_back(static_cast<uint32_t>(config.atomic_inc_address.value()));
            monitored_args.push_back(
                static_cast<uint32_t>(config.parameters.num_packets / monitor.laps) *
                config.parameters.atomic_inc_val.value_or(1));
            monitored_args.push_back(monitor.laps);
            monitored_args.push_back(stamp_offset);
            monitored_args.push_back(monitor.inject_cycles);
            monitored_args.push_back(monitor.inject_block);
            stamp_offset += monitor.laps;
        }
        TT_FATAL(
            monitored_args.size() / kMonitorArgsPerConfig <= DLOG_MAX_MONITORED_PER_RECEIVER &&
                stamp_offset <= DLOG_DATA_CAPACITY,
            "Core {}: {} monitored configs with {} laps in all exceed a receiver's stamp space ({} configs, {} words)",
            core,
            monitored_args.size() / kMonitorArgsPerConfig,
            stamp_offset,
            DLOG_MAX_MONITORED_PER_RECEIVER,
            DLOG_DATA_CAPACITY);

        const auto num_monitored = static_cast<uint32_t>(monitored_args.size() / kMonitorArgsPerConfig);

        // Some configs' payloads are checked on the core's compute engine instead of by the receiver
        // (sfpu_verify_configs); the kernel follows each config's choice at runtime.
        const std::vector<bool> sfpu_configs = sfpu_verify_configs(receiver, benchmark_mode_);
        sfpu_coverage_.receiver_configs += sfpu_configs.size();
        sfpu_coverage_.verified += std::count(sfpu_configs.begin(), sfpu_configs.end(), true);

        // Get connection count and generate all connection args via FabricConnectionManager (for credit return)
        size_t num_connections = connection_manager_.get_connection_count_for_core(core, TestWorkerType::RECEIVER);

        // Check if this core has mux connections
        bool has_mux_connections = connection_manager_.is_mux_client(core);
        uint32_t num_muxes_to_terminate = connection_manager_.get_num_muxes_to_terminate();

        // Compile-time args (order must match receiver kernel .cpp file)
        std::vector<uint32_t> ct_args = {
            is_2D_routing_enabled ? 1u : 0u,                       /* IS_2D_FABRIC */
            receiver.configs_.size(),                              /* NUM_TRAFFIC_CONFIGS */
            benchmark_mode_ ? 1u : 0u,                             /* BENCHMARK_MODE */
            receiver_memory_map_->common.get_kernel_config_size(), /* KERNEL_CONFIG_BUFFER_SIZE */
            (uint32_t)num_connections,                             /* NUM_CREDIT_CONNECTIONS */
            has_mux_connections ? 1u : 0u,                         /* HAS_MUX_CONNECTIONS */
            num_muxes_to_terminate,                                /* NUM_MUXES_TO_TERMINATE */
            signal_ready ? 1u : 0u,                                /* SIGNAL_READY */
            num_monitored                                          /* NUM_MONITORED */
        };

        // Runtime args: memory map args + credit connection args + traffic-to-connection mapping
        std::vector<uint32_t> rt_args = receiver_memory_map_->get_memory_map_args();

        // Add all connection args via FabricConnectionManager (for credit return)
        auto connection_args = connection_manager_.generate_connection_args_for_core(
            core, TestWorkerType::RECEIVER, device_info_provider_, fabric_node_id_, program_handle_);
        rt_args.insert(rt_args.end(), connection_args.begin(), connection_args.end());

        // Build traffic config to credit connection mapping (same as sender side)
        // Query the array index for each traffic config's connection key
        for (const auto& [config, credit_connection_key] : receiver.configs_) {
            uint8_t connection_idx = 0xFF;  // Invalid index by default

            if (credit_connection_key.has_value()) {
                uint32_t array_idx = connection_manager_.get_connection_array_index_for_key(
                    core, TestWorkerType::RECEIVER, credit_connection_key.value());

                TT_FATAL(
                    array_idx < num_connections,
                    "Connection array idx should be < num_connections. Got idx {}, num_connections {}",
                    array_idx,
                    num_connections);
                connection_idx = static_cast<uint8_t>(array_idx);
            }

            rt_args.push_back(connection_idx);
        }

        std::vector<std::pair<size_t, size_t>> addresses_and_size_to_clear;

        // The host paces a host RDMA flow on the receiver's per-config count of checked packets, so such a receiver
        // publishes the counts after every packet instead of every so often.
        const bool has_host_rdma_config = std::any_of(
            receiver.configs_.begin(), receiver.configs_.end(), [](const auto& config_and_key) {
                return config_and_key.first.host_rdma;
            });
        std::map<std::string, std::string> extra_defines;
        if (has_host_rdma_config) {
            extra_defines["FABRIC_TEST_RECEIVER_PROGRESS_INTERVAL"] = "1";
        }

        // The host clears the result buffer when it reads it while the kernel runs: for progress monitoring, and for
        // the counts of host RDMA configs, which must not show the previous test's before the kernel starts.
        if (progress_monitoring_enabled_ || has_host_rdma_config) {
            receiver_memory_map_->common.validate_per_config_capacity(static_cast<uint8_t>(receiver.configs_.size()));
            addresses_and_size_to_clear.push_back(
                {receiver_memory_map_->get_result_buffer_address(), receiver_memory_map_->get_result_buffer_size()});
        }

        // Local args for traffic configs
        std::vector<uint32_t> local_args;
        if (!receiver.configs_.empty()) {
            const auto first_traffic_args = receiver.configs_[0].first.get_args(sfpu_configs[0]);
            local_args.reserve(local_args.size() + (receiver.configs_.size() * first_traffic_args.size()));
            local_args.insert(local_args.end(), first_traffic_args.begin(), first_traffic_args.end());

            // clear out the atomic inc address if used
            if (receiver.configs_[0].first.atomic_inc_address.has_value()) {
                addresses_and_size_to_clear.push_back(
                    {receiver.configs_[0].first.atomic_inc_address.value(), sizeof(uint32_t)});
            }

            for (size_t i = 1; i < receiver.configs_.size(); ++i) {
                const auto& traffic_config = receiver.configs_[i].first;
                const auto traffic_args = traffic_config.get_args(sfpu_configs[i]);
                local_args.insert(local_args.end(), traffic_args.begin(), traffic_args.end());

                // clear out the atomic inc address if used
                if (traffic_config.atomic_inc_address.has_value()) {
                    addresses_and_size_to_clear.push_back(
                        {traffic_config.atomic_inc_address.value(), sizeof(uint32_t)});
                }
            }
        }

        // Add mux termination local args (empty vector if not a mux client)
        auto mux_termination_local_args =
            connection_manager_.generate_mux_termination_local_args_for_core(core, device_info_provider_);
        local_args.insert(local_args.end(), mux_termination_local_args.begin(), mux_termination_local_args.end());

        if (!mux_termination_local_args.empty()) {
            addresses_and_size_to_clear.push_back(
                {receiver_memory_map_->get_mux_termination_sync_address(),
                 receiver_memory_map_->get_mux_termination_sync_size()});
        }

        if (std::find(sfpu_configs.begin(), sfpu_configs.end(), true) != sfpu_configs.end()) {
            create_sfpu_payload_verifier(core, receiver, sfpu_configs);
        } else if (sfpu_placeholders) {
            placeholder_cores.push_back(core);
        }
        // Where the receiver counts itself on entry (SIGNAL_READY): the chip's sync core
        if (signal_ready) {
            local_args.push_back(sync_core_noc_encoding);
            local_args.push_back(sender_memory_map_->get_sync_receivers_ready_address());
        }
        // D1 monitored configs, after the ready-signal args (tt_fabric_test_receiver.cpp reads them in this order).
        local_args.insert(local_args.end(), monitored_args.begin(), monitored_args.end());

        receiver.create_kernel(
            coord_,
            ct_args,
            rt_args,
            local_args,
            receiver_memory_map_->get_local_args_address(),
            receiver_memory_map_->get_local_args_size(),
            addresses_and_size_to_clear,
            tt::tt_metal::NOC::RISCV_0_default,
            extra_defines);

        log_debug(tt::LogTest, "Created receiver kernel on core {}", core);
    }

    if (!placeholder_cores.empty()) {
        std::vector<std::pair<uint8_t, tt::DataFormat>> cbs = {
            {SFPU_VERIFY_REQ_CB_INDEX, tt::DataFormat::UInt32}, {SFPU_VERIFY_FLAG_CB_INDEX, tt::DataFormat::Int32}};
        for (uint32_t i = 0; i < SFPU_VERIFY_MAX_CONFIGS; i++) {
            cbs.emplace_back(SFPU_VERIFY_DATA_CB_BASE + i, tt::DataFormat::Int32);
        }
        create_sfpu_placeholder_cbs(placeholder_cores, receiver_memory_map_->get_result_buffer_address(), cbs);
    }
}

void TestDevice::create_stimulus_kernels() {
    if (this->stimuli_.empty()) {
        return;
    }
    TT_FATAL(sender_memory_map_ != nullptr, "Sender memory map is required for creating stimulus kernels");
    TT_FATAL(sender_memory_map_->is_valid(), "Sender memory map is invalid");

    for (const auto& [core, stimulus] : this->stimuli_) {
        // exp 09: a Tensix poster. Its local args (the service's channel, the encoded request) exist only once the
        // service has started, so the host driver writes them then (HostRdmaDriver::start_services), before launch. It
        // posts on the NoC the routers credit the service on, whose NIU on the service core maps the queue to L1.
        if (stimulus.flows_.size() == 1 && stimulus.flows_[0].schedule.has_value() &&
            stimulus.flows_[0].schedule->poster == RdmaPoster::Tensix) {
            const auto& router_config = tt::tt_metal::MetalContext::instance()
                                            .get_control_plane()
                                            .get_fabric_context()
                                            .get_builder_context()
                                            .get_fabric_router_config();
            const tt::tt_metal::NOC credit_noc = router_config.requires_forced_assignment_to_noc1()
                                                     ? tt::tt_metal::NOC::NOC_1
                                                     : tt::tt_metal::NOC::NOC_0;
            stimulus.create_kernel(
                coord_,
                {},
                {sender_memory_map_->get_local_args_address(),
                 sender_memory_map_->get_result_buffer_address(),
                 sender_memory_map_->get_kernel_config_address()},
                {},
                sender_memory_map_->get_local_args_address(),
                sender_memory_map_->get_local_args_size(),
                {{sender_memory_map_->get_result_buffer_address(), sender_memory_map_->get_result_buffer_size()}},
                credit_noc);
            log_debug(tt::LogTest, "Created host_rdma Tensix poster kernel on core {}", core);
            continue;
        }
        // The flow count is a runtime arg, so every stimulus core shares one kernel build. The kernel keeps its
        // per-flow state in the kernel config region.
        const std::vector<uint32_t> rt_args = {
            sender_memory_map_->get_local_args_address(),
            sender_memory_map_->get_result_buffer_address(),
            sender_memory_map_->get_kernel_config_address(),
            static_cast<uint32_t>(stimulus.flows_.size())};

        std::vector<uint32_t> local_args;
        local_args.reserve(stimulus.flows_.size() * STIMULUS_FLOW_ARG_WORDS);
        // The host reads wrptr and the kernel reads rdptr as soon as they run: both start from zero.
        std::vector<std::pair<size_t, size_t>> addresses_and_size_to_clear = {
            {sender_memory_map_->get_result_buffer_address(), sender_memory_map_->get_result_buffer_size()}};
        for (uint32_t flow_idx = 0; flow_idx < stimulus.flows_.size(); flow_idx++) {
            const TestStimulusFlowConfig& config = stimulus.flows_[flow_idx];
            const StimulusFlowLayout layout = stimulus.flow_layout(flow_idx);
            local_args.insert(
                local_args.end(),
                {config.num_requests,
                 config.seed,
                 config.request_bytes,
                 layout.ring_base,
                 layout.ring_bytes,
                 layout.wrptr_addr,
                 layout.rdptr_addr});
            addresses_and_size_to_clear.push_back({layout.wrptr_addr, 2 * STIMULUS_POINTER_STRIDE_BYTES});
        }

        stimulus.create_kernel(
            coord_,
            {},
            rt_args,
            local_args,
            sender_memory_map_->get_local_args_address(),
            sender_memory_map_->get_local_args_size(),
            addresses_and_size_to_clear);

        log_debug(tt::LogTest, "Created stimulus kernel on core {}", core);
    }
}

void TestDevice::create_sfpu_placeholder_cbs(
    const std::vector<tt::tt_metal::CoreCoord>& cores,
    uint32_t address,
    const std::vector<std::pair<uint8_t, tt::DataFormat>>& cbs) {
    perf_breakdown::ScopedDetail phase("sub_ck_sfpu_bufs");
    const auto* fixture = dynamic_cast<const TestFixture*>(this->device_info_provider_.get());
    TT_FATAL(fixture != nullptr, "Failed to cast device_info_provider to TestFixture");
    // No kernel reads or writes a placeholder CB, so they all lie over the same 16 B of each core, at any address.
    constexpr uint32_t PLACEHOLDER_BYTES = 16;
    auto buffer = fixture->create_mesh_buffer_helper(cores, address, PLACEHOLDER_BYTES);
    auto* device_buffer = buffer->get_device_buffer(coord_);
    sfpu_payload_buffers_.push_back(std::move(buffer));

    std::set<tt::tt_metal::CoreRange> core_ranges;
    for (const auto& core : cores) {
        core_ranges.insert(tt::tt_metal::CoreRange(core));
    }
    const tt::tt_metal::CoreRangeSet core_set(core_ranges);
    for (const auto& [index, format] : cbs) {
        tt::tt_metal::CircularBufferConfig config(PLACEHOLDER_BYTES, {{index, format}});
        config.set_page_size(index, PLACEHOLDER_BYTES);
        config.set_globally_allocated_address(*device_buffer);
        tt::tt_metal::CreateCircularBuffer(program_handle_, core_set, config);
    }
}

RoutingDirection TestDevice::get_forwarding_direction(
    const std::unordered_map<RoutingDirection, uint32_t>& hops) const {
    return this->route_manager_->get_forwarding_direction(hops);
}

RoutingDirection TestDevice::get_forwarding_direction(
    const FabricNodeId& src_node_id, const FabricNodeId& dst_node_id) const {
    return this->route_manager_->get_forwarding_direction(src_node_id, dst_node_id);
}

std::vector<uint32_t> TestDevice::get_forwarding_link_indices_in_direction(const RoutingDirection& direction) const {
    // Z is intentionally rejected here: a single direction can land on multiple peer
    // chips on Z, so resolving link indices without a concrete destination is undefined.
    // Callers with a known destination should use the 3-arg overload
    // get_forwarding_link_indices_in_direction(src, dst, direction). Callers that only
    // need to validate / enumerate physical links in a direction should query
    // ControlPlane::get_active_fabric_eth_channels_in_direction(src, direction) directly.
    TT_FATAL(
        direction != RoutingDirection::Z,
        "TestDevice::get_forwarding_link_indices_in_direction(direction) does not support Z "
        "(node {}). Use the (src, dst, direction) overload, or query the control plane's "
        "active eth channels in the direction directly.",
        this->fabric_node_id_);
    const auto link_indices =
        this->route_manager_->get_forwarding_link_indices_in_direction(this->fabric_node_id_, direction);
    TT_FATAL(
        !link_indices.empty(),
        "No forwarding link indices found in direction: {} from {}",
        direction,
        this->fabric_node_id_);
    return link_indices;
}

std::vector<uint32_t> TestDevice::get_forwarding_link_indices_in_direction(
    const FabricNodeId& src_node_id, const FabricNodeId& dst_node_id, const RoutingDirection& direction) const {
    const auto link_indices =
        this->route_manager_->get_forwarding_link_indices_in_direction(src_node_id, dst_node_id, direction);
    TT_FATAL(
        !link_indices.empty(),
        "No forwarding link indices found in direction: {} from {}",
        direction,
        this->fabric_node_id_);
    return link_indices;
}

void TestDevice::validate_results() const {
    TT_FATAL(
        false,
        "validate_results is deprecated. Use initiate_results_readback and validate_results_after_readback instead");
    this->validate_sender_results();
    this->validate_receiver_results();
}

TestDevice::ValidationReadOps TestDevice::initiate_results_readback() const {
    ValidationReadOps ops;

    // Get sender cores
    std::vector<tt::tt_metal::CoreCoord> sender_cores;
    sender_cores.reserve(this->senders_.size());
    for (const auto& [core, _] : this->senders_) {
        sender_cores.push_back(core);
    }

    if (!sender_cores.empty()) {
        ops.has_senders = true;
        // Cast to TestFixture to access the new methods
        const auto* fixture = dynamic_cast<const TestFixture*>(this->device_info_provider_.get());
        TT_FATAL(fixture != nullptr, "Failed to cast device_info_provider to TestFixture");
        ops.sender_op = fixture->initiate_read_buffer_from_cores(
            this->coord_,
            sender_cores,
            this->sender_memory_map_->get_result_buffer_address(),
            this->sender_memory_map_->get_result_buffer_size());
    }

    // Get receiver cores
    std::vector<tt::tt_metal::CoreCoord> receiver_cores;
    receiver_cores.reserve(this->receivers_.size());
    for (const auto& [core, _] : this->receivers_) {
        receiver_cores.push_back(core);
    }

    if (!receiver_cores.empty()) {
        ops.has_receivers = true;
        const auto* fixture = dynamic_cast<const TestFixture*>(this->device_info_provider_.get());
        TT_FATAL(fixture != nullptr, "Failed to cast device_info_provider to TestFixture");
        ops.receiver_op = fixture->initiate_read_buffer_from_cores(
            this->coord_,
            receiver_cores,
            this->receiver_memory_map_->get_result_buffer_address(),
            this->receiver_memory_map_->get_result_buffer_size());
    }

    // Get stimulus cores
    std::vector<tt::tt_metal::CoreCoord> stimulus_cores;
    stimulus_cores.reserve(this->stimuli_.size());
    for (const auto& [core, _] : this->stimuli_) {
        stimulus_cores.push_back(core);
    }

    if (!stimulus_cores.empty()) {
        ops.has_stimuli = true;
        const auto* fixture = dynamic_cast<const TestFixture*>(this->device_info_provider_.get());
        TT_FATAL(fixture != nullptr, "Failed to cast device_info_provider to TestFixture");
        ops.stimulus_op = fixture->initiate_read_buffer_from_cores(
            this->coord_,
            stimulus_cores,
            this->sender_memory_map_->get_result_buffer_address(),
            this->sender_memory_map_->get_result_buffer_size());
    }

    return ops;
}

// TT_FABRIC_TEST_PERF_PER_CORE=1: one line per sender core with its loop and wait times and what its configs send to
// (distinct destination chips, hops to them, distinct first-hop connections), to see which cores set the device time.
void TestDevice::log_sender_core_perf(
    const tt::tt_metal::CoreCoord& core,
    const TestSender& sender,
    const std::vector<uint32_t>& words,
    uint32_t aiclk_mhz) const {
    const auto read_slot_cycles = [&words](uint32_t slot) {
        const uint32_t idx = perf_breakdown::PERF_BREAKDOWN_BASE_WORD_INDEX + 2 * slot;
        return idx + 1 < words.size()
                   ? static_cast<uint64_t>(words[idx]) | (static_cast<uint64_t>(words[idx + 1]) << 32)
                   : uint64_t{0};
    };
    const double cycles_per_ms = aiclk_mhz > 0 ? aiclk_mhz * 1000.0 : 1.0;

    std::set<FabricNodeId> destinations;
    std::unordered_set<ConnectionKey, ConnectionKeyHash> first_hop_connections;
    uint32_t total_hops = 0;
    uint32_t max_hops = 0;
    for (const auto& [config, connection_keys] : sender.configs_) {
        if (!connection_keys.empty()) {
            first_hop_connections.insert(connection_keys.front());
        }
        uint32_t config_hops = 0;
        for (const auto& dst : config.dst_node_ids) {
            destinations.insert(dst);
            uint32_t dst_hops = 0;
            for (const auto& [direction, hops] : this->route_manager_->get_hops_to_chip(this->fabric_node_id_, dst)) {
                dst_hops += hops;
            }
            config_hops = std::max(config_hops, dst_hops);
        }
        total_hops += config_hops;
        max_hops = std::max(max_hops, config_hops);
    }
    const size_t num_configs = sender.configs_.size();
    log_info(
        tt::LogTest,
        "PERF_CORE snd dev={} core={} configs={} dsts={} hops={:.1f}/{} first_hop_conns={} loop_ms={:.1f} "
        "slot_wait_ms={:.1f} fill_ms={:.1f} credit_blk={}",
        this->fabric_node_id_,
        core.str(),
        num_configs,
        destinations.size(),
        num_configs > 0 ? static_cast<double>(total_hops) / num_configs : 0.0,
        max_hops,
        first_hop_connections.size(),
        read_slot_cycles(perf_breakdown::S_LOOP) / cycles_per_ms,
        read_slot_cycles(perf_breakdown::S_SLOT_WAIT) / cycles_per_ms,
        read_slot_cycles(perf_breakdown::S_FILL) / cycles_per_ms,
        read_slot_cycles(perf_breakdown::S_CREDIT_BLOCKED));
}

void TestDevice::validate_results_after_readback(const ValidationReadOps& ops) const {
    const auto* fixture = dynamic_cast<const TestFixture*>(this->device_info_provider_.get());
    TT_FATAL(fixture != nullptr, "Failed to cast device_info_provider to TestFixture");

    const bool collect_perf = perf_breakdown::enabled();
    auto& perf_collector = perf_breakdown::Collector::get();
    if (collect_perf) {
        perf_collector.set_aiclk_mhz(fixture->get_device_frequency_mhz(this->fabric_node_id_));
    }

    // Validate senders
    if (ops.has_senders) {
        auto data = fixture->complete_read_buffer_from_cores(ops.sender_op);
        for (const auto& [core, sender] : this->senders_) {
            bool pass = sender.validate_results(data.at(core));
            TT_FATAL(pass, "Sender on device: {} core: {} failed", this->fabric_node_id_, core);
            if (collect_perf) {
                perf_collector.add_sender(data.at(core), sender.configs_.size());
            }
            if (collect_perf && perf_breakdown::perf_per_core()) {
                log_sender_core_perf(
                    core, sender, data.at(core), fixture->get_device_frequency_mhz(this->fabric_node_id_));
            }
            if (collect_perf && perf_breakdown::hot_detail_period() > 0) {
                const auto& words = data.at(core);
                perf_collector.add_sender_hot_detail(
                    words,
                    static_cast<uint64_t>(words[TT_FABRIC_WORD_CNT_INDEX]) |
                        (static_cast<uint64_t>(words[TT_FABRIC_WORD_CNT_INDEX + 1]) << 32));
            }
            if (collect_perf && perf_breakdown::perf_sched()) {
                std::unordered_map<ConnectionKey, uint32_t, ConnectionKeyHash> configs_per_connection;
                for (const auto& [config, connection_keys] : sender.configs_) {
                    configs_per_connection[connection_keys.front()]++;
                }
                std::vector<perf_breakdown::SchedConfigInfo> sched_configs;
                for (const auto& [config, connection_keys] : sender.configs_) {
                    perf_breakdown::SchedConfigInfo info{
                        .conn_load = configs_per_connection.at(connection_keys.front())};
                    if (config.hops.has_value()) {
                        for (const auto& [direction, hops] : *config.hops) {
                            info.hops += hops;
                        }
                    } else {
                        for (const auto& dst : config.dst_node_ids) {
                            uint32_t dst_hops = 0;
                            for (const auto& [direction, hops] :
                                 this->route_manager_->get_hops_to_chip(this->fabric_node_id_, dst)) {
                                dst_hops += hops;
                            }
                            info.hops = std::max(info.hops, dst_hops);
                        }
                    }
                    sched_configs.push_back(info);
                }
                perf_collector.add_sender_sched(data.at(core), sched_configs);
            }
        }
    }

    // Validate receivers
    if (ops.has_receivers) {
        auto data = fixture->complete_read_buffer_from_cores(ops.receiver_op);
        for (const auto& [core, receiver] : this->receivers_) {
            bool pass = receiver.validate_results(data.at(core));
            TT_FATAL(pass, "Receiver on device: {} core: {} failed", this->fabric_node_id_, core);
            if (collect_perf) {
                perf_collector.add_receiver(data.at(core), receiver.configs_.size());
            }
        }
    }

    // Validate stimuli
    if (ops.has_stimuli) {
        auto data = fixture->complete_read_buffer_from_cores(ops.stimulus_op);
        for (const auto& [core, stimulus] : this->stimuli_) {
            bool pass = stimulus.validate_results(data.at(core));
            TT_FATAL(pass, "Stimulus on device: {} core: {} failed", this->fabric_node_id_, core);
        }
    }
}

void TestDevice::validate_sender_results() const {
    std::vector<tt::tt_metal::CoreCoord> sender_cores;
    sender_cores.reserve(this->senders_.size());
    for (const auto& [core, _] : this->senders_) {
        sender_cores.push_back(core);
    }

    if (sender_cores.empty()) {
        return;
    }

    // capture data from all the cores and then indidividually validate
    auto data = this->device_info_provider_->read_buffer_from_cores(
        this->coord_,
        sender_cores,
        sender_memory_map_->get_result_buffer_address(),
        sender_memory_map_->get_result_buffer_size());

    // validate data
    for (const auto& [core, sender] : this->senders_) {
        bool pass = sender.validate_results(data.at(core));
        TT_FATAL(pass, "Sender on device: {} core: {} failed", this->fabric_node_id_, core);
    }
}

void TestDevice::validate_receiver_results() const {
    std::vector<tt::tt_metal::CoreCoord> receiver_cores;
    receiver_cores.reserve(this->receivers_.size());
    for (const auto& [core, _] : this->receivers_) {
        receiver_cores.push_back(core);
    }

    if (receiver_cores.empty()) {
        return;
    }

    // capture data from all the cores and then indidividually validate
    auto data = this->device_info_provider_->read_buffer_from_cores(
        this->coord_,
        receiver_cores,
        receiver_memory_map_->get_result_buffer_address(),
        receiver_memory_map_->get_result_buffer_size());

    // validate data
    for (const auto& [core, receiver] : this->receivers_) {
        bool pass = receiver.validate_results(data.at(core));
        TT_FATAL(pass, "Receiver on device: {} core: {} failed", this->fabric_node_id_, core);
    }
}

void TestDevice::set_local_runtime_args_for_core(
    const MeshCoordinate& device_coord,
    tt::tt_metal::CoreCoord logical_core,
    uint32_t local_args_address,
    const std::vector<uint32_t>& args) const {
    device_info_provider_->write_data_to_core(device_coord, logical_core, local_args_address, args);
}

void TestDevice::write_local_args(
    const MeshCoordinate& device_coord,
    tt::tt_metal::CoreCoord logical_core,
    uint32_t address,
    const std::vector<uint32_t>& args) {
    if (defer_host_writes_) {
        deferred_host_writes_.push_back(
            {.device_coord = device_coord, .logical_core = logical_core, .address = address, .args = args});
        return;
    }
    set_local_runtime_args_for_core(device_coord, logical_core, address, args);
}

void TestDevice::zero_core_region(
    const MeshCoordinate& device_coord, tt::tt_metal::CoreCoord logical_core, uint32_t address, uint32_t num_bytes) {
    if (defer_host_writes_) {
        deferred_host_writes_.push_back(
            {.device_coord = device_coord, .logical_core = logical_core, .address = address, .zero_bytes = num_bytes});
        return;
    }
    device_info_provider_->zero_out_buffer_on_cores(device_coord, {logical_core}, address, num_bytes);
}

void TestDevice::flush_deferred_host_writes() {
    for (const auto& write : deferred_host_writes_) {
        if (write.zero_bytes > 0) {
            device_info_provider_->zero_out_buffer_on_cores(
                write.device_coord, {write.logical_core}, write.address, write.zero_bytes);
        } else {
            set_local_runtime_args_for_core(write.device_coord, write.logical_core, write.address, write.args);
        }
    }
    deferred_host_writes_.clear();
}

size_t TestDevice::get_latency_send_buffer_address(const SenderMemoryMap& sender_memory_map) {
    // Send buffer starts after the latency result buffer
    // Results are stored as uint32_t elapsed times (1 per sample)
    return sender_memory_map.get_result_buffer_address() + (TestDevice::MAX_LATENCY_SAMPLES * sizeof(uint32_t));
}

size_t TestDevice::get_latency_receive_buffer_address(const SenderMemoryMap& sender_memory_map, uint32_t payload_size) {
    // Receive buffer starts after the send buffer
    // Send buffer size must accommodate the full message payload
    TT_FATAL(payload_size > 0, "Latency payload size must be greater than 0");
    return get_latency_send_buffer_address(sender_memory_map) + payload_size;
}

void TestDevice::create_latency_sender_kernel(
    tt::tt_metal::CoreCoord core,
    FabricNodeId dest_node,
    uint32_t payload_size,
    uint32_t num_samples,
    NocSendType noc_send_type,
    tt::tt_metal::CoreCoord responder_virtual_core) {
    log_debug(tt::LogTest, "Creating latency sender kernel on node: {}", fabric_node_id_);

    // Use static memory map address for semaphore (same as bandwidth tests)
    // Both sender and responder use the same memory layout, so they share the sync address
    uint32_t semaphore_address = sender_memory_map_->get_local_sync_address();

    // Get topology information
    const bool is_2d_fabric = device_info_provider_->is_2D_routing_enabled();

    // Compute routing information
    uint32_t num_hops = 0;
    if (!is_2d_fabric) {
        // For 1D topology, compute hop distance
        auto hops_map = route_manager_->get_hops_to_chip(fabric_node_id_, dest_node);
        // For 1D (linear/ring), sum all hops (there should only be one non-zero direction)
        for (const auto& [dir, hop_count] : hops_map) {
            num_hops += hop_count;
        }
    }

    // Register fabric connection to mark ethernet link as "used"
    // This is required for telemetry and code profiling to know which cores to read from
    // Use the 3-arg overload (src, dst, direction) so this works for Z, where a single
    // direction can have multiple peer chips and the single-arg overload is undefined.
    RoutingDirection outgoing_direction = get_forwarding_direction(fabric_node_id_, dest_node);
    auto available_links = get_forwarding_link_indices_in_direction(fabric_node_id_, dest_node, outgoing_direction);
    TT_FATAL(
        !available_links.empty(),
        "No forwarding links available in direction {} from node {} to node {}",
        static_cast<int>(outgoing_direction),
        fabric_node_id_,
        dest_node);
    uint32_t link_idx = available_links[0];  // Use first available link

    // Compile-time args: fused_sync, sem_inc_only, is_2d_fabric
    bool enable_fused_payload_with_sync = (noc_send_type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC);
    bool sem_inc_only = (payload_size == 0);
    std::vector<uint32_t> ct_args = {
        enable_fused_payload_with_sync ? 1u : 0u, sem_inc_only ? 1u : 0u, is_2d_fabric ? 1u : 0u};

    // Runtime args
    // Calculate send and receive buffer addresses after timestamp storage
    TT_FATAL(
        num_samples <= MAX_LATENCY_SAMPLES,
        "Latency test num_samples ({}) exceeds maximum supported samples ({}). "
        "Increase RESULT_BUFFER_SIZE or reduce num_samples.",
        num_samples,
        MAX_LATENCY_SAMPLES);

    uint32_t send_buffer_address = get_latency_send_buffer_address(*sender_memory_map_);
    uint32_t receive_buffer_address = get_latency_receive_buffer_address(*sender_memory_map_, payload_size);

    // responder_virtual_core comes from the latency setup (LatencySenderSetup)
    // Build runtime args - routing parameters differ between 1D and 2D
    std::vector<uint32_t> rt_args = {
        sender_memory_map_->get_result_buffer_address(),  // result buffer for latency samples
        semaphore_address,                                // shared semaphore address (same offset on all devices)
        payload_size,                                     // payload size
        num_samples,                                      // number of latency samples to collect
        send_buffer_address,                              // sender's send buffer (to write before sending)
        receive_buffer_address,                           // sender's receive buffer (to wait on)
        static_cast<uint32_t>(responder_virtual_core.x),  // responder's virtual NOC X coordinate
        static_cast<uint32_t>(responder_virtual_core.y),  // responder's virtual NOC Y coordinate
    };

    // Add topology-specific routing information
    if (!is_2d_fabric) {
        // 1D: add hop count
        rt_args.push_back(num_hops);
    } else {
        // 2D: add device and mesh IDs (for Hybrid Mesh routing)
        rt_args.push_back(dest_node.chip_id);
        rt_args.push_back(dest_node.mesh_id.get());
    }

    // Add fabric connection args
    tt::tt_fabric::append_fabric_connection_rt_args(
        device_info_provider_->get_mesh_device(),
        fabric_node_id_,
        dest_node,
        link_idx,
        program_handle_,
        {core},
        rt_args);

    const std::vector<std::pair<size_t, size_t>>& addresses_and_size_to_clear = {
        {semaphore_address, sender_memory_map_->get_local_sync_region_size()}};

    senders_.at(core).create_kernel(coord_, ct_args, rt_args, {}, {}, {}, addresses_and_size_to_clear);

    log_debug(
        tt::LogTest,
        "Created latency sender kernel on core {} with shared semaphore address 0x{:x}",
        core,
        semaphore_address);
}

void TestDevice::create_latency_responder_kernel(
    tt::tt_metal::CoreCoord core,
    FabricNodeId sender_node,
    uint32_t payload_size,
    uint32_t num_samples,
    NocSendType noc_send_type,
    uint32_t sender_send_buffer_address,
    uint32_t sender_receive_buffer_address,
    tt::tt_metal::CoreCoord sender_virtual_core) {
    log_debug(tt::LogTest, "Creating latency responder kernel on node: {}", fabric_node_id_);

    // Use static memory map address for semaphore (same as bandwidth tests)
    // Both sender and responder use the same memory layout, so they share the sync address
    uint32_t semaphore_address = sender_memory_map_->get_local_sync_address();

    // Get topology information
    const bool is_2d_fabric = device_info_provider_->is_2D_routing_enabled();

    // Compute routing information
    uint32_t num_hops_back = 0;
    if (!is_2d_fabric) {
        // For 1D topology, compute hop distance back to sender
        auto hops_map = route_manager_->get_hops_to_chip(fabric_node_id_, sender_node);
        // For 1D (linear/ring), sum all hops (there should only be one non-zero direction)
        for (const auto& [dir, hop_count] : hops_map) {
            num_hops_back += hop_count;
        }
    }

    // Register fabric connection to mark ethernet link as "used"
    // This is required for telemetry and code profiling to know which cores to read from
    // Note: Responder sends back to sender, so use RECEIVER worker type (similar to flow control credits)
    // Use the 3-arg overload (src, dst, direction) so this works for Z, where a single
    // direction can have multiple peer chips and the single-arg overload is undefined.
    RoutingDirection outgoing_direction = get_forwarding_direction(fabric_node_id_, sender_node);
    auto available_links = get_forwarding_link_indices_in_direction(fabric_node_id_, sender_node, outgoing_direction);
    TT_FATAL(
        !available_links.empty(),
        "No forwarding links available in direction {} from node {} to node {}",
        static_cast<int>(outgoing_direction),
        fabric_node_id_,
        sender_node);
    uint32_t link_idx = available_links[0];  // Use first available link

    // Compile-time args: fused_sync, sem_inc_only, is_2d_fabric, use_dynamic_routing
    bool enable_fused_payload_with_sync = (noc_send_type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC);
    bool sem_inc_only = (payload_size == 0);
    std::vector<uint32_t> ct_args = {
        enable_fused_payload_with_sync ? 1u : 0u, sem_inc_only ? 1u : 0u, is_2d_fabric ? 1u : 0u};

    // Runtime args
    // Calculate responder's receive buffer and sender's receive buffer addresses
    constexpr uint32_t MAX_LATENCY_SAMPLES = 1024;
    TT_FATAL(
        num_samples <= MAX_LATENCY_SAMPLES,
        "Latency test num_samples ({}) exceeds maximum supported samples ({}). "
        "Increase RESULT_BUFFER_SIZE or reduce num_samples.",
        num_samples,
        MAX_LATENCY_SAMPLES);

    // The sender's buffer addresses and core come from the latency setup (LatencyResponderSetup)
    // Responder receives from sender's send buffer
    uint32_t responder_receive_buffer_address = sender_send_buffer_address;

    // Build runtime args - routing parameters differ between 1D and 2D
    std::vector<uint32_t> rt_args = {
        sender_memory_map_->get_result_buffer_address(),  // local buffer for timestamp storage
        semaphore_address,                                // shared semaphore address (same offset on all devices)
        payload_size,                                     // payload size
        num_samples,                                      // number of latency samples to collect
        responder_receive_buffer_address,                 // responder's receive buffer (receives from sender)
        sender_receive_buffer_address,                    // sender's receive buffer (responder writes here)
        static_cast<uint32_t>(sender_virtual_core.x),     // sender's virtual NOC X coordinate
        static_cast<uint32_t>(sender_virtual_core.y),     // sender's virtual NOC Y coordinate
    };

    // Add topology-specific routing information (for sending back to sender)
    if (!is_2d_fabric) {
        // 1D: add hop count back to sender
        rt_args.push_back(num_hops_back);
    } else {
        // 2D: add device and mesh IDs for sender (for Hybrid Mesh routing)
        rt_args.push_back(sender_node.chip_id);
        rt_args.push_back(sender_node.mesh_id.get());
    }

    // Add fabric connection args (back to sender)
    tt::tt_fabric::append_fabric_connection_rt_args(
        device_info_provider_->get_mesh_device(),
        fabric_node_id_,
        sender_node,
        link_idx,
        program_handle_,
        {core},
        rt_args);

    const std::vector<std::pair<size_t, size_t>>& addresses_and_size_to_clear = {
        {semaphore_address, sender_memory_map_->get_local_sync_region_size()}};

    receivers_.at(core).create_kernel(coord_, ct_args, rt_args, {}, {}, {}, addresses_and_size_to_clear);

    log_debug(
        tt::LogTest,
        "Created latency responder kernel on core {} with shared semaphore address 0x{:x}",
        core,
        semaphore_address);
}

// Set kernel source for specific workers (used by latency tests to override default kernels)
void TestDevice::set_sender_kernel_src(tt::tt_metal::CoreCoord core, const std::string& kernel_src) {
    auto it = senders_.find(core);
    if (it != senders_.end()) {
        it->second.set_kernel_src(kernel_src);
    }
}

void TestDevice::set_receiver_kernel_src(tt::tt_metal::CoreCoord core, const std::string& kernel_src) {
    auto it = receivers_.find(core);
    if (it != receivers_.end()) {
        it->second.set_kernel_src(kernel_src);
    }
}

// TestSender accessor implementations (need complete TestDevice)
uint64_t TestSender::get_total_packets() const {
    uint64_t total = 0;
    for (const auto& [config, _] : configs_) {
        total += config.parameters.num_packets;
    }

    return total;
}

}  // namespace tt::tt_fabric::fabric_tests
