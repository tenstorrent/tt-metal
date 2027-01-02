// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_trimming_import.hpp"

#include <algorithm>
#include <limits>
#include <string>

#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>
#include <yaml-cpp/yaml.h>

#include "tt_metal/fabric/channel_trimming_io.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"  // NocSendType

namespace tt::tt_fabric {

namespace {

// Map NocSendType string name back to its enum value.
// Returns -1 if the string is not recognized.
int parse_noc_send_type(const std::string& name) {
    if (name == "NOC_UNICAST_WRITE") {
        return NocSendType::NOC_UNICAST_WRITE;
    }
    if (name == "NOC_UNICAST_INLINE_WRITE") {
        return NocSendType::NOC_UNICAST_INLINE_WRITE;
    }
    if (name == "NOC_UNICAST_ATOMIC_INC") {
        return NocSendType::NOC_UNICAST_ATOMIC_INC;
    }
    if (name == "NOC_FUSED_UNICAST_ATOMIC_INC") {
        return NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC;
    }
    if (name == "NOC_UNICAST_SCATTER_WRITE") {
        return NocSendType::NOC_UNICAST_SCATTER_WRITE;
    }
    if (name == "NOC_MULTICAST_WRITE") {
        return NocSendType::NOC_MULTICAST_WRITE;
    }
    if (name == "NOC_MULTICAST_ATOMIC_INC") {
        return NocSendType::NOC_MULTICAST_ATOMIC_INC;
    }
    if (name == "NOC_UNICAST_READ") {
        return NocSendType::NOC_UNICAST_READ;
    }
    if (name == "NOC_SPARSE_MCAST_WRITE") {
        return NocSendType::NOC_SPARSE_MCAST_WRITE;
    }
    return -1;
}

std::optional<Vc0TrimFastPathInfo> try_derive_vc0_trim_fast_path_info_impl(
    const ChannelTrimmingOverrides& entry,
    std::size_t actual_sender_channels_vc0,
    const ChannelTrimmingGlobalOverrides& global_overrides) {
    if (global_overrides.per_vc[0].has_override()) {
        return std::nullopt;
    }

    Vc0TrimFastPathInfo info{};

    const std::size_t vc0_mask_width =
        std::min<std::size_t>(actual_sender_channels_vc0, std::numeric_limits<uint16_t>::digits);
    const std::size_t packet_size_scan_width =
        std::min(vc0_mask_width, entry.sender_channel_max_packet_size_seen_bytes_by_vc.size());
    const uint16_t vc0_mask = vc0_mask_width == 0 ? 0 : static_cast<uint16_t>((1u << vc0_mask_width) - 1u);
    const uint16_t vc0_sender_mask = entry.sender_channel_used_bitfield_by_vc & vc0_mask;
    const bool vc0_sender_idle = vc0_sender_mask == 0;
    const bool vc0_worker_only = vc0_sender_mask == 0x1u;
    const bool vc0_receiver_observed_traffic = entry.is_receiver_channel_data_forwarded(0);
    const bool vc0_has_downstream_router_forwarding = entry.sender_channel_forwarded_to_bitfield_by_vc[0] != 0;
    const bool vc0_has_no_downstream_forwarding =
        !vc0_receiver_observed_traffic || !vc0_has_downstream_router_forwarding;

    info.worker_only_nonforwarding = vc0_worker_only && vc0_has_no_downstream_forwarding;
    info.terminal_only_nonforwarding =
        vc0_sender_idle && vc0_receiver_observed_traffic && !vc0_has_downstream_router_forwarding;
    info.terminal_or_source_only = (vc0_sender_idle || vc0_worker_only) && vc0_has_no_downstream_forwarding;
    info.vc0_sender_used_mask = vc0_sender_mask;
    info.vc0_receiver_observed_traffic = vc0_receiver_observed_traffic;

    uint16_t max_packet_size_bytes = 0;
    for (std::size_t channel = 0; channel < packet_size_scan_width; ++channel) {
        if ((vc0_sender_mask & (1u << channel)) != 0) {
            max_packet_size_bytes =
                std::max(max_packet_size_bytes, entry.sender_channel_max_packet_size_seen_bytes_by_vc[channel]);
        }
    }
    if (max_packet_size_bytes != 0) {
        info.local_sender_max_packet_size_bytes = max_packet_size_bytes;
    }

    return info;
}

// Import sender_channels sequence into the entry's per-channel arrays and forwarded-to bitfields.
void import_sender_channels(const YAML::Node& chan_data, ChannelTrimmingOverrides& entry) {
    if (!chan_data["sender_channels"]) {
        return;
    }
    for (const auto& sc : chan_data["sender_channels"]) {
        size_t ch = sc["id"].as<size_t>();
        if (ch >= entry.sender_channel_min_packet_size_seen_bytes_by_vc.size()) {
            continue;
        }
        if (sc["min_packet_size_bytes"]) {
            entry.sender_channel_min_packet_size_seen_bytes_by_vc[ch] = sc["min_packet_size_bytes"].as<uint16_t>();
        }
        if (sc["max_packet_size_bytes"]) {
            entry.sender_channel_max_packet_size_seen_bytes_by_vc[ch] = sc["max_packet_size_bytes"].as<uint16_t>();
        }
        if (sc["forwarded_from_receiver_vcs"]) {
            for (const auto& vc_node : sc["forwarded_from_receiver_vcs"]) {
                size_t vc = vc_node.as<size_t>();
                if (vc < entry.sender_channel_forwarded_to_bitfield_by_vc.size()) {
                    entry.sender_channel_forwarded_to_bitfield_by_vc[vc] |= (1u << ch);
                }
            }
        }
    }
}

// Import sender_channel_forwarded_to_by_vc sequence into per-vc forwarding bitfields.
void import_sender_forwarded_to_bitfields(const YAML::Node& chan_data, ChannelTrimmingOverrides& entry) {
    if (!chan_data["sender_channel_forwarded_to_by_vc"]) {
        return;
    }
    for (const auto& vc_entry : chan_data["sender_channel_forwarded_to_by_vc"]) {
        size_t vc = vc_entry["vc"].as<size_t>();
        if (vc >= entry.sender_channel_forwarded_to_bitfield_by_vc.size()) {
            continue;
        }
        if (vc_entry["bitfield"]) {
            entry.sender_channel_forwarded_to_bitfield_by_vc[vc] =
                parse_hex_bitfield(vc_entry["bitfield"].as<std::string>());
        }
    }
}

// Import noc_send_types_by_vc sequence into the entry's per-vc noc send type bitfields.
void import_noc_send_types(const YAML::Node& chan_data, ChannelTrimmingOverrides& entry) {
    if (!chan_data["noc_send_types_by_vc"]) {
        return;
    }
    for (const auto& vc_entry : chan_data["noc_send_types_by_vc"]) {
        size_t vc = vc_entry["vc"].as<size_t>();
        if (vc >= entry.used_noc_send_type_by_vc_bitfield.size()) {
            continue;
        }
        if (vc_entry["types"]) {
            for (const auto& type_node : vc_entry["types"]) {
                int type_val = parse_noc_send_type(type_node.as<std::string>());
                if (type_val >= 0) {
                    entry.used_noc_send_type_by_vc_bitfield[vc] |= (1u << type_val);
                }
            }
        }
    }
}

}  // namespace

std::optional<Vc0TrimFastPathInfo> try_derive_vc0_trim_fast_path_info(
    const ChannelTrimmingOverrides& entry,
    std::size_t actual_sender_channels_vc0,
    const ChannelTrimmingGlobalOverrides& global_overrides) {
    return try_derive_vc0_trim_fast_path_info_impl(entry, actual_sender_channels_vc0, global_overrides);
}

bool deadlock_avoidance_after_trim(bool deadlock_avoidance, bool vc0_terminal_or_source_only, bool vc1_forwards) {
    return deadlock_avoidance && !(vc0_terminal_or_source_only && !vc1_forwards);
}

bool vc0_speedy_path_enabled(
    std::size_t actual_sender_channels_vc0, bool deadlock_avoidance_enabled, const Vc0TrimFastPathInfo& info) {
    // The speedy path has no first-level ack, so it is only usable where deadlock avoidance is
    // off: either the direction never had it, or this link dropped it (terminal_or_source_only).
    const bool deadlock_avoidance_off = !deadlock_avoidance_enabled || info.terminal_or_source_only;
    return (actual_sender_channels_vc0 == 1 && !deadlock_avoidance_enabled) ||
           ((info.worker_only_nonforwarding || info.enable_terminal_speedy_rx) && deadlock_avoidance_off);
}

bool vc0_receiver_can_be_speedy(const std::optional<Vc0TrimFastPathInfo>& profile, uint32_t num_downstreams) {
    return num_downstreams == 0 ||
           (profile.has_value() && (profile->worker_only_nonforwarding || profile->enable_terminal_speedy_rx));
}

void apply_vc0_trim_fast_path_link_symmetry(
    Vc0TrimFastPathInfo& local_info, const std::optional<Vc0TrimFastPathInfo>& peer_info) {
    const bool peer_known = peer_info.has_value();
    // Dropping deadlock avoidance / first-level ack needs both ends to have nothing to forward.
    local_info.terminal_or_source_only =
        local_info.terminal_or_source_only && peer_known && peer_info->terminal_or_source_only;
    // The speedy receiver returns every credit to sender channel 0, so it can only face a peer
    // that transmits from channel 0 alone. A router whose receiver 0 is idle never runs it.
    const bool peer_sends_from_worker_channel_only = peer_known && (peer_info->vc0_sender_used_mask & ~0x1u) == 0;
    if (local_info.vc0_receiver_observed_traffic && !peer_sends_from_worker_channel_only) {
        local_info.worker_only_nonforwarding = false;
    }
}

void apply_vc0_trim_fast_path_peer_info(
    Vc0TrimFastPathInfo& local_info, const Vc0TrimFastPathInfo& peer_info, bool allow_terminal_speedy_rx) {
    local_info.peer_sender_max_packet_size_bytes = peer_info.local_sender_max_packet_size_bytes;
    local_info.enable_terminal_speedy_rx =
        allow_terminal_speedy_rx && local_info.terminal_only_nonforwarding && peer_info.worker_only_nonforwarding;
}

Vc0LinkTrimResolution resolve_vc0_link_trim(
    const Vc0TrimFastPathInfo& local_row,
    std::optional<Vc0TrimFastPathInfo> peer_row,
    std::size_t actual_sender_channels_vc0,
    bool base_deadlock_avoidance,
    bool allow_terminal_speedy_rx) {
    Vc0LinkTrimResolution resolution{.info = local_row};
    apply_vc0_trim_fast_path_link_symmetry(resolution.info, peer_row);
    if (peer_row.has_value()) {
        apply_vc0_trim_fast_path_link_symmetry(*peer_row, local_row);
        const bool local_can_use_speedy_vc0 =
            vc0_speedy_path_enabled(actual_sender_channels_vc0, base_deadlock_avoidance, resolution.info) ||
            resolution.info.terminal_only_nonforwarding;
        if (local_can_use_speedy_vc0) {
            apply_vc0_trim_fast_path_peer_info(resolution.info, *peer_row, allow_terminal_speedy_rx);
        }
    }
    resolution.speedy = vc0_speedy_path_enabled(actual_sender_channels_vc0, base_deadlock_avoidance, resolution.info);
    return resolution;
}

uint32_t limit_credit_amortization_frequency_by_packet_size(
    uint32_t default_frequency,
    uint32_t reference_packet_size_bytes,
    std::optional<uint16_t> max_packet_size_bytes,
    bool log_missing_packet_size_metadata) {
    if (default_frequency == 0 || reference_packet_size_bytes == 0) {
        return default_frequency;
    }
    if (!max_packet_size_bytes.has_value() || *max_packet_size_bytes == 0) {
        if (log_missing_packet_size_metadata && default_frequency != 1) {
            log_debug(
                tt::LogFabric,
                "Channel trimming: limiting credit amortization frequency from {} to 1 because packet-size metadata "
                "is unavailable",
                default_frequency);
        }
        return 1;
    }
    if (*max_packet_size_bytes <= reference_packet_size_bytes) {
        return default_frequency;
    }

    const uint64_t reference_batch_size_bytes = static_cast<uint64_t>(default_frequency) * reference_packet_size_bytes;
    const uint32_t packet_limited_frequency =
        static_cast<uint32_t>(reference_batch_size_bytes / *max_packet_size_bytes);
    const uint32_t limited_frequency = std::max<uint32_t>(std::min(default_frequency, packet_limited_frequency), 1);
    if (limited_frequency != default_frequency) {
        log_debug(
            tt::LogFabric,
            "Channel trimming: limiting credit amortization frequency from {} to {} for observed packet size {} bytes "
            "against reference packet size {} bytes",
            default_frequency,
            limited_frequency,
            *max_packet_size_bytes,
            reference_packet_size_bytes);
    }
    return limited_frequency;
}

ChannelTrimmingOverrideMap load_channel_trimming_overrides(const std::string& yaml_path) {
    log_info(tt::LogFabric, "Loading channel trimming profile from: {}", yaml_path);

    YAML::Node root = YAML::LoadFile(yaml_path);
    TT_FATAL(
        root["channel_trimming_capture"],
        "Trimming profile YAML missing 'channel_trimming_capture' root key: {}",
        yaml_path);

    ChannelTrimmingOverrideMap overrides;
    const auto& capture = root["channel_trimming_capture"];

    auto chip_keys = collect_map_keys(capture);
    for (const auto& chip_key : chip_keys) {
        ChipId chip_id = parse_chip_key(chip_key);
        const auto& channels = capture[chip_key];

        auto chan_keys = collect_map_keys(channels);
        for (const auto& chan_key : chan_keys) {
            chan_id_t eth_chan = parse_eth_channel_key(chan_key);
            const auto& chan_data = channels[chan_key];

            ChannelTrimmingOverrides entry;
            // Match device-side initialization: min packet size starts at max sentinel
            entry.sender_channel_min_packet_size_seen_bytes_by_vc.fill(std::numeric_limits<uint16_t>::max());

            if (chan_data["sender_channel_used_bitfield"]) {
                entry.sender_channel_used_bitfield_by_vc =
                    parse_hex_bitfield(chan_data["sender_channel_used_bitfield"].as<std::string>());
            }

            if (chan_data["receiver_channel_data_forwarded_bitfield"]) {
                entry.receiver_channel_data_forwarded_bitfield_by_vc =
                    parse_hex_bitfield(chan_data["receiver_channel_data_forwarded_bitfield"].as<std::string>());
            }

            import_sender_channels(chan_data, entry);
            import_sender_forwarded_to_bitfields(chan_data, entry);
            import_noc_send_types(chan_data, entry);

            uint64_t key = make_override_key(chip_id, eth_chan);
            overrides[key] = entry;

            log_debug(
                tt::LogFabric,
                "  chip={} eth_chan={}: sender_used=0x{:04X} rx_fwd=0x{:04X}",
                chip_id,
                eth_chan,
                entry.sender_channel_used_bitfield_by_vc,
                entry.receiver_channel_data_forwarded_bitfield_by_vc);
        }
    }

    log_info(tt::LogFabric, "Loaded {} channel trimming overrides from profile", overrides.size());
    return overrides;
}

uint32_t captured_sender_id(const CapturedRouterMap& routers, uint64_t key, uint32_t channel) {
    const auto router = routers.find(key);
    if (router == routers.end()) {
        return channel;
    }
    const auto& senders = router->second.senders;
    const auto sender =
        std::find_if(senders.begin(), senders.end(), [&](const CapturedSender& s) { return s.channel == channel; });
    TT_FATAL(sender != senders.end(), "Channel trimming: router {} has no sender {}", router->second.router, channel);
    return sender->id;
}

CapturedRouterMap load_captured_routers(const std::string& yaml_path) {
    const YAML::Node root = YAML::LoadFile(yaml_path);
    CapturedRouterMap routers;
    for (const auto& chip : root["channel_trimming_capture"]) {
        const ChipId chip_id = parse_chip_key(chip.first.as<std::string>());
        for (const auto& chan : chip.second) {
            const auto& row = chan.second;
            if (!row["router"] || !row["senders"]) {
                continue;
            }
            CapturedRouter router{.router = row["router"].as<std::string>()};
            for (const auto& sender : row["senders"]) {
                router.senders.push_back({.name = sender["name"].as<std::string>(), .id = sender["id"].as<uint32_t>()});
            }
            routers.emplace(
                make_override_key(chip_id, parse_eth_channel_key(chan.first.as<std::string>())), std::move(router));
        }
    }
    return routers;
}

ChannelTrimmingGlobalOverrides load_channel_trimming_global_overrides(const std::string& yaml_path) {
    log_info(tt::LogFabric, "Loading channel trimming global overrides from: {}", yaml_path);

    YAML::Node root = YAML::LoadFile(yaml_path);
    TT_FATAL(
        root["channel_trimming_overrides"],
        "Override YAML missing 'channel_trimming_overrides' root key: {}",
        yaml_path);

    ChannelTrimmingGlobalOverrides overrides;
    const auto& overrides_node = root["channel_trimming_overrides"];

    auto vc_keys = collect_map_keys(overrides_node);
    for (const auto& vc_key : vc_keys) {
        // Parse "vcN" → N
        TT_FATAL(
            vc_key.size() >= 3 && vc_key.substr(0, 2) == "vc",
            "Invalid VC key '{}' in override YAML (expected 'vc0', 'vc1', ...)",
            vc_key);
        size_t vc = std::stoul(vc_key.substr(2));
        TT_FATAL(
            vc < builder_config::MAX_NUM_VCS,
            "VC index {} exceeds MAX_NUM_VCS ({}) in override YAML",
            vc,
            builder_config::MAX_NUM_VCS);

        const auto& vc_node = overrides_node[vc_key];
        auto& vc_override = overrides.per_vc[vc];

        if (vc_node["force_enable_all_sender_channels"]) {
            vc_override.force_enable_all_sender_channels = vc_node["force_enable_all_sender_channels"].as<bool>();
        }
        if (vc_node["force_enable_all_receiver_channels"]) {
            vc_override.force_enable_all_receiver_channels = vc_node["force_enable_all_receiver_channels"].as<bool>();
        }
        if (vc_node["force_enable_sender_channels"]) {
            std::vector<size_t> indices;
            indices.reserve(vc_node["force_enable_sender_channels"].size());
            for (const auto& idx_node : vc_node["force_enable_sender_channels"]) {
                indices.push_back(idx_node.as<size_t>());
            }
            vc_override.force_enable_sender_channels = std::move(indices);
        }
        if (vc_node["force_enable_receiver_channels"]) {
            std::vector<size_t> indices;
            indices.reserve(vc_node["force_enable_receiver_channels"].size());
            for (const auto& idx_node : vc_node["force_enable_receiver_channels"]) {
                indices.push_back(idx_node.as<size_t>());
            }
            vc_override.force_enable_receiver_channels = std::move(indices);
        }

        log_debug(
            tt::LogFabric,
            "  VC{}: force_all_sender={} force_all_receiver={} sender_indices={} receiver_indices={}",
            vc,
            vc_override.force_enable_all_sender_channels.value_or(false),
            vc_override.force_enable_all_receiver_channels.value_or(false),
            vc_override.force_enable_sender_channels.has_value() ? vc_override.force_enable_sender_channels->size() : 0,
            vc_override.force_enable_receiver_channels.has_value() ? vc_override.force_enable_receiver_channels->size()
                                                                   : 0);
    }

    log_info(tt::LogFabric, "Loaded channel trimming global overrides from: {}", yaml_path);
    return overrides;
}

}  // namespace tt::tt_fabric
