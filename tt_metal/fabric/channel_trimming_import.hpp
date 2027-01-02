// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <tt-umd/types/cluster_descriptor_types.hpp>  // ChipId
#include <hostdevcommon/fabric_common.h>                   // chan_id_t

#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_trimming_types.hpp"

namespace tt::tt_fabric {

// Reuse the capture data structure for import overrides so export and import are consistent.
// Sized by the routers' MAX_NUM_SENDER_CHANNELS without a forwarding VC2 (trimming isn't supported with one).
using ChannelTrimmingOverrides = FabricDatapathUsageL1Results<
    true,
    builder_config::MAX_NUM_VCS,
    builder_config::num_max_sender_channels_without_vc2_forwarding>;
static_assert(
    builder_config::num_max_sender_channels <= sizeof(uint16_t) * 8,
    "Channel trimming sender masks must cover every flattened sender channel");
static_assert(
    builder_config::MAX_NUM_VCS <= sizeof(uint16_t) * 8,
    "Channel trimming receiver masks must cover every virtual channel");

struct Vc0TrimFastPathInfo {
    bool terminal_or_source_only = false;
    bool worker_only_nonforwarding = false;
    bool terminal_only_nonforwarding = false;
    bool enable_terminal_speedy_rx = false;
    // Raw VC0 usage of this router's own row, kept so the link peer can check what it will
    // receive from us: which sender channels ever transmitted, and whether receiver 0 saw traffic.
    uint16_t vc0_sender_used_mask = 0;
    bool vc0_receiver_observed_traffic = false;
    std::optional<uint16_t> local_sender_max_packet_size_bytes;
    std::optional<uint16_t> peer_sender_max_packet_size_bytes;
};

// Key: pack(chip_id, eth_channel_id) → overrides
using ChannelTrimmingOverrideMap = std::unordered_map<uint64_t, ChannelTrimmingOverrides>;

inline uint64_t make_override_key(ChipId chip_id, chan_id_t eth_chan) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(chip_id)) << 32) | eth_chan;
}

// One of a router's senders in a capture: its name ("vc0/worker", "vc0/fwd<W"; in 1D the one forwarding sender is
// "vc0/fwd"), its id in the capture's bitfields (its flat channel on a stock-sized router, whatever sized the captured
// one), and its flat channel on the captured router (not in the file).
struct CapturedSender {
    std::string name;
    uint32_t id = 0;
    uint32_t channel = 0;
};

// A captured router: its place in the fabric ("m0.c6.E.p0") and every sender it had, used or not.
struct CapturedRouter {
    std::string router;
    std::vector<CapturedSender> senders;
};

// By make_override_key, like ChannelTrimmingOverrideMap
using CapturedRouterMap = std::unordered_map<uint64_t, CapturedRouter>;

// The id a capture gives sender `channel` of the router at `key`: `routers` has it where routers size their own
// channels; elsewhere it is the channel.
uint32_t captured_sender_id(const CapturedRouterMap& routers, uint64_t key, uint32_t channel);

// A router's profile row where each router sizes its own channels: in the router's own channel numbers, global
// overrides applied (graph/channel_trimming.hpp).
struct RouterTrimmingRow {
    ChannelTrimmingOverrides row;
    std::size_t vc0_senders = 0;
};
using RouterTrimmingRows = std::unordered_map<uint64_t, RouterTrimmingRow>;

// True only when imported capture YAML contained an explicit row for this router.
// Override-only mode may synthesize a fully-enabled baseline later, but that
// synthetic state must not be treated as trustworthy forwarding metadata.
inline bool has_real_channel_trimming_capture_entry(
    const std::optional<ChannelTrimmingOverrideMap>& capture_overrides, ChipId chip_id, chan_id_t eth_chan) {
    if (!capture_overrides.has_value()) {
        return false;
    }
    return capture_overrides->contains(make_override_key(chip_id, eth_chan));
}

// Per-VC override specification for channel trimming.
// Sender and receiver overrides are independent — specifying only sender overrides
// for a VC will not affect receiver bits, and vice versa.
// When a field has a value, it REPLACES the capture's decision for that VC+direction.
struct ChannelTrimmingVcOverride {
    std::optional<bool> force_enable_all_sender_channels;               // true = enable all senders on this VC
    std::optional<std::vector<size_t>> force_enable_sender_channels;    // VC-relative indices
    std::optional<bool> force_enable_all_receiver_channels;             // true = enable all receivers on this VC
    std::optional<std::vector<size_t>> force_enable_receiver_channels;  // VC-relative indices

    bool has_sender_override() const {
        return force_enable_all_sender_channels.has_value() || force_enable_sender_channels.has_value();
    }
    bool has_receiver_override() const {
        return force_enable_all_receiver_channels.has_value() || force_enable_receiver_channels.has_value();
    }
    bool has_override() const { return has_sender_override() || has_receiver_override(); }
};

// Global overrides that apply across all routers, keyed by VC.
struct ChannelTrimmingGlobalOverrides {
    std::array<ChannelTrimmingVcOverride, builder_config::MAX_NUM_VCS> per_vc = {};

    bool has_any_override() const {
        for (const auto& vc_override : per_vc) {
            if (vc_override.has_override()) {
                return true;
            }
        }
        return false;
    }
};

// Parse a previously exported channel trimming capture YAML and return per-router overrides.
ChannelTrimmingOverrideMap load_channel_trimming_overrides(const std::string& yaml_path);

// The routers and senders the same capture names. A router of a capture that names none (an older one) is absent.
CapturedRouterMap load_captured_routers(const std::string& yaml_path);

// Parse a channel trimming global override YAML and return global overrides.
ChannelTrimmingGlobalOverrides load_channel_trimming_global_overrides(const std::string& yaml_path);

// Derive trusted trim-aware VC0 fast-path metadata for a single router after overrides have been resolved.
// Returns nullopt when VC0 forwarding capture cannot be trusted for fast-path inference.
std::optional<Vc0TrimFastPathInfo> try_derive_vc0_trim_fast_path_info(
    const ChannelTrimmingOverrides& entry,
    std::size_t actual_sender_channels_vc0,
    const ChannelTrimmingGlobalOverrides& global_overrides);

// Deadlock avoidance after trimming: VC0's terminal/source-only trim drops it only where VC1 doesn't forward too.
bool deadlock_avoidance_after_trim(bool deadlock_avoidance, bool vc0_terminal_or_source_only, bool vc1_forwards);

// Whether VC0 can use the speedy path after trimming has been resolved.
bool vc0_speedy_path_enabled(
    std::size_t actual_sender_channels_vc0, bool deadlock_avoidance_enabled, const Vc0TrimFastPathInfo& info);

// Whether the speedy path, which turns the VC0 receiver's forwarding off, fits what the receiver does: the profile
// showed that it forwards nothing, or it has no downstream on any VC it forwards into. That the router has one VC0
// sender says neither: it may be all the router has, or all trimming left it.
bool vc0_receiver_can_be_speedy(const std::optional<Vc0TrimFastPathInfo>& profile, uint32_t num_downstreams);

// Deadlock avoidance / first-level ack and the speedy receiver are link protocols: a sender with
// first-level ack returns credits upstream only on acks, and a receiver without it never sends
// them, so both ends of a cable must decide alike. Trimming derives these from each router's own
// row; this keeps the protocol-dropping choices only when the peer's row agrees. An unresolved
// peer (another rank's mesh, or no row) keeps deadlock avoidance / first-level ack and never runs
// the speedy receiver. A sender-only row may still run the speedy sender where the direction has
// no deadlock avoidance: it writes src_ch_id, so a normal receiver credits it correctly.
void apply_vc0_trim_fast_path_link_symmetry(
    Vc0TrimFastPathInfo& local_info, const std::optional<Vc0TrimFastPathInfo>& peer_info);

// Propagate sender packet-size metadata across a physical link. Terminal speedy RX
// remains a 2D-only optimization and additionally requires a matching worker-only peer.
void apply_vc0_trim_fast_path_peer_info(
    Vc0TrimFastPathInfo& local_info, const Vc0TrimFastPathInfo& peer_info, bool allow_terminal_speedy_rx);

// One router's VC0 fast-path choices, resolved against the router on the other end of its link.
// Deadlock avoidance / first-level ack stay on unless info.terminal_or_source_only.
struct Vc0LinkTrimResolution {
    Vc0TrimFastPathInfo info;
    bool speedy = false;
};

// Resolve a router's own row against its link peer's own row (nullopt when the peer is unresolved).
Vc0LinkTrimResolution resolve_vc0_link_trim(
    const Vc0TrimFastPathInfo& local_row,
    std::optional<Vc0TrimFastPathInfo> peer_row,
    std::size_t actual_sender_channels_vc0,
    bool base_deadlock_avoidance,
    bool allow_terminal_speedy_rx);

// Keep the existing packet-count amortization for normal-sized packets, but cap
// the number of packets batched so that a batch does not exceed the same byte
// budget when a trimmed speedy path carries larger packets. Missing packet-size
// metadata (including an observed size of zero) uses the conservative single-packet cadence.
uint32_t limit_credit_amortization_frequency_by_packet_size(
    uint32_t default_frequency,
    uint32_t reference_packet_size_bytes,
    std::optional<uint16_t> max_packet_size_bytes,
    bool log_missing_packet_size_metadata = true);

// The row of a router with every channel in use: what an override without a profile starts from.
ChannelTrimmingOverrides every_channel_used(
    const std::array<std::size_t, builder_config::MAX_NUM_VCS>& sender_channels_per_vc,
    const std::array<std::size_t, builder_config::MAX_NUM_VCS>& receiver_channels_per_vc);

// Apply global overrides to a per-router trimming entry using replacement semantics.
// Sender and receiver overrides are applied independently per VC.
// sender_channels_per_vc and receiver_channels_per_vc provide the topology-known channel counts.
void apply_global_overrides_to_entry(
    ChannelTrimmingOverrides& entry,
    const ChannelTrimmingGlobalOverrides& global_overrides,
    const std::array<std::size_t, builder_config::MAX_NUM_VCS>& sender_channels_per_vc,
    const std::array<std::size_t, builder_config::MAX_NUM_VCS>& receiver_channels_per_vc);

}  // namespace tt::tt_fabric
