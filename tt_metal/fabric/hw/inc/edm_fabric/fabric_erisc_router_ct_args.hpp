// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/fabric_common.h"
#include "hostdevcommon/fabric_router_shape.h"

#include "tt_metal/fabric/hw/inc/edm_fabric/compile_time_arg_tmp.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_trimming.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/telemetry/fabric_bandwidth_telemetry.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/telemetry/fabric_code_profiling.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_static_channels_ct_args.hpp"
#include "hostdevcommon/fabric_telemetry_msgs.h"
#include "api/alignment.h"

#include <array>
#include <utility>

// Convenience macro for named compile-time arg lookup
#define NAMED_CT_ARG(name) get_named_compile_time_arg_val(name)

constexpr bool has_named_ct_arg(std::string_view name) {
    for (const auto& [arg_name, arg_value] : named_args_map) {
        if (name == arg_name) {
            return true;
        }
    }
    return false;
}
#define NAMED_CT_ARG_OR(name, fallback) (has_named_ct_arg(name) ? NAMED_CT_ARG(name) : (fallback))

// The router's shape (hostdevcommon/fabric_router_shape.h).
constexpr tt::tt_fabric::RouterShape router_shape = tt::tt_fabric::read_router_shape(
    [](std::string_view name) constexpr { return get_named_ct_arg(name); },
    [](std::string_view name) constexpr { return has_named_ct_arg(name); });

// CHANNEL CONSTANTS
// ETH TXQ SELECTION

constexpr size_t NUM_ROUTER_CARDINAL_DIRECTIONS = 4;

// ============================================================================
// Stream IDs (from named compile-time arguments)
// ============================================================================
constexpr uint32_t to_receiver_0_pkts_sent_id = NAMED_CT_ARG("TO_RECEIVER_0_PKTS_SENT_ID");
constexpr uint32_t to_receiver_1_pkts_sent_id = NAMED_CT_ARG("TO_RECEIVER_1_PKTS_SENT_ID");
constexpr uint32_t to_receiver_2_pkts_sent_id = NAMED_CT_ARG("TO_RECEIVER_2_PKTS_SENT_ID");
constexpr uint32_t to_sender_0_pkts_acked_id = NAMED_CT_ARG("TO_SENDER_0_PKTS_ACKED_ID");
constexpr uint32_t to_sender_1_pkts_acked_id = NAMED_CT_ARG("TO_SENDER_1_PKTS_ACKED_ID");
constexpr uint32_t to_sender_2_pkts_acked_id = NAMED_CT_ARG("TO_SENDER_2_PKTS_ACKED_ID");
constexpr uint32_t to_sender_3_pkts_acked_id = NAMED_CT_ARG("TO_SENDER_3_PKTS_ACKED_ID");
// A five-wide VC0 needs a fifth first-level-ack stream. Set to the sentinel when no such sender
// exists, or when VC0 carries its credits in L1 counters.
constexpr uint32_t to_sender_4_pkts_acked_id = NAMED_CT_ARG("TO_SENDER_4_PKTS_ACKED_ID");
// An inter-domain fabric's VC0 is six wide (its relay sender, builder_config::inter_domain_relay_sender_channel).
constexpr uint32_t to_sender_5_pkts_acked_id = NAMED_CT_ARG("TO_SENDER_5_PKTS_ACKED_ID");
constexpr uint32_t to_sender_0_pkts_completed_id = NAMED_CT_ARG("TO_SENDER_0_PKTS_COMPLETED_ID");
constexpr uint32_t to_sender_1_pkts_completed_id = NAMED_CT_ARG("TO_SENDER_1_PKTS_COMPLETED_ID");
constexpr uint32_t to_sender_2_pkts_completed_id = NAMED_CT_ARG("TO_SENDER_2_PKTS_COMPLETED_ID");
constexpr uint32_t to_sender_3_pkts_completed_id = NAMED_CT_ARG("TO_SENDER_3_PKTS_COMPLETED_ID");
constexpr uint32_t to_sender_4_pkts_completed_id = NAMED_CT_ARG("TO_SENDER_4_PKTS_COMPLETED_ID");
constexpr uint32_t to_sender_5_pkts_completed_id = NAMED_CT_ARG("TO_SENDER_5_PKTS_COMPLETED_ID");
constexpr uint32_t to_sender_6_pkts_completed_id = NAMED_CT_ARG("TO_SENDER_6_PKTS_COMPLETED_ID");
constexpr uint32_t to_sender_7_pkts_completed_id = NAMED_CT_ARG("TO_SENDER_7_PKTS_COMPLETED_ID");
constexpr uint32_t to_sender_8_pkts_completed_id = NAMED_CT_ARG("TO_SENDER_8_PKTS_COMPLETED_ID");
constexpr uint32_t vc_0_free_slots_from_downstream_edge_1_stream_id =
    NAMED_CT_ARG("VC0_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_1_STREAM_ID");
constexpr uint32_t vc_0_free_slots_from_downstream_edge_2_stream_id =
    NAMED_CT_ARG("VC0_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_2_STREAM_ID");
constexpr uint32_t vc_0_free_slots_from_downstream_edge_3_stream_id =
    NAMED_CT_ARG("VC0_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_3_STREAM_ID");
constexpr uint32_t vc_0_free_slots_from_downstream_edge_4_stream_id =
    NAMED_CT_ARG("VC0_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_4_STREAM_ID");
constexpr uint32_t vc_1_free_slots_from_downstream_edge_1_stream_id =
    NAMED_CT_ARG("VC1_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_1_STREAM_ID");
constexpr uint32_t vc_1_free_slots_from_downstream_edge_2_stream_id =
    NAMED_CT_ARG("VC1_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_2_STREAM_ID");
constexpr uint32_t vc_1_free_slots_from_downstream_edge_3_stream_id =
    NAMED_CT_ARG("VC1_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_3_STREAM_ID");
constexpr uint32_t vc_1_free_slots_from_downstream_edge_4_stream_id =
    NAMED_CT_ARG("VC1_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_4_STREAM_ID");
constexpr uint32_t vc_2_free_slots_from_downstream_edge_1_stream_id =
    NAMED_CT_ARG_OR("VC2_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_1_STREAM_ID", tt::tt_fabric::k_unused_stream_id);
constexpr uint32_t vc_2_free_slots_from_downstream_edge_2_stream_id =
    NAMED_CT_ARG_OR("VC2_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_2_STREAM_ID", tt::tt_fabric::k_unused_stream_id);
constexpr uint32_t vc_2_free_slots_from_downstream_edge_3_stream_id =
    NAMED_CT_ARG_OR("VC2_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_3_STREAM_ID", tt::tt_fabric::k_unused_stream_id);
constexpr uint32_t vc_2_free_slots_from_downstream_edge_4_stream_id =
    NAMED_CT_ARG_OR("VC2_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_4_STREAM_ID", tt::tt_fabric::k_unused_stream_id);
constexpr uint32_t vc2_receiver_free_slots_stream_id = NAMED_CT_ARG("VC2_RECEIVER_FREE_SLOTS_STREAM_ID");
constexpr uint32_t sender_channel_0_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_0_FREE_SLOTS_STREAM_ID");
constexpr uint32_t sender_channel_1_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_1_FREE_SLOTS_STREAM_ID");
constexpr uint32_t sender_channel_2_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_2_FREE_SLOTS_STREAM_ID");
constexpr uint32_t sender_channel_3_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_3_FREE_SLOTS_STREAM_ID");
constexpr uint32_t sender_channel_4_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_4_FREE_SLOTS_STREAM_ID");
constexpr uint32_t sender_channel_5_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_5_FREE_SLOTS_STREAM_ID");
constexpr uint32_t sender_channel_6_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_6_FREE_SLOTS_STREAM_ID");
constexpr uint32_t sender_channel_7_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_7_FREE_SLOTS_STREAM_ID");
constexpr uint32_t sender_channel_8_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_8_FREE_SLOTS_STREAM_ID");
// Reachable once VC0 is five wide: VC2's sender then sits at flat index 9 rather than 8.
constexpr uint32_t sender_channel_9_free_slots_stream_id = NAMED_CT_ARG("SENDER_CHANNEL_9_FREE_SLOTS_STREAM_ID");
// Positions 10..13: past VC0, VC1 and a forwarding VC2 (inter-domain fabrics, with a relay sender); other fabrics'
// MAX_NUM_SENDER_CHANNELS stops at 10.
constexpr uint32_t sender_channel_10_free_slots_stream_id =
    NAMED_CT_ARG_OR("SENDER_CHANNEL_10_FREE_SLOTS_STREAM_ID", tt::tt_fabric::k_unused_stream_id);
constexpr uint32_t sender_channel_11_free_slots_stream_id =
    NAMED_CT_ARG_OR("SENDER_CHANNEL_11_FREE_SLOTS_STREAM_ID", tt::tt_fabric::k_unused_stream_id);
constexpr uint32_t sender_channel_12_free_slots_stream_id =
    NAMED_CT_ARG_OR("SENDER_CHANNEL_12_FREE_SLOTS_STREAM_ID", tt::tt_fabric::k_unused_stream_id);
constexpr uint32_t sender_channel_13_free_slots_stream_id =
    NAMED_CT_ARG_OR("SENDER_CHANNEL_13_FREE_SLOTS_STREAM_ID", tt::tt_fabric::k_unused_stream_id);
constexpr uint32_t tensix_relay_local_free_slots_stream_id = NAMED_CT_ARG("TENSIX_RELAY_LOCAL_FREE_SLOTS_STREAM_ID");
constexpr uint32_t MULTI_RISC_TEARDOWN_SYNC_STREAM_ID = NAMED_CT_ARG("MULTI_RISC_TEARDOWN_SYNC_STREAM_ID");
constexpr uint32_t ETH_RETRAIN_LINK_SYNC_STREAM_ID = NAMED_CT_ARG("ETH_RETRAIN_LINK_SYNC_STREAM_ID");

// ============================================================================
// Maximum channel counts
// ============================================================================
constexpr size_t MAX_NUM_SENDER_CHANNELS = router_shape.max_sender_channels;
// Every sender channel position a router can have (the per-position tables below list them all, then keep the
// first MAX_NUM_SENDER_CHANNELS).
constexpr size_t SENDER_CHANNEL_POSITIONS = 14;
static_assert(MAX_NUM_SENDER_CHANNELS <= SENDER_CHANNEL_POSITIONS);
constexpr size_t MAX_NUM_RECEIVER_CHANNELS = NAMED_CT_ARG("MAX_NUM_RECEIVER_CHANNELS");
constexpr size_t MAX_NUM_VCS = NAMED_CT_ARG("MAX_NUM_VCS");
// Actual per-VC sender counts (emitted by builder, must be declared before use)
constexpr size_t ACTUAL_VC0_SENDER_CHANNELS = NAMED_CT_ARG("ACTUAL_VC0_SENDER_CHANNELS");
constexpr size_t ACTUAL_VC1_SENDER_CHANNELS = NAMED_CT_ARG("ACTUAL_VC1_SENDER_CHANNELS");
constexpr size_t ACTUAL_VC2_SENDER_CHANNELS = NAMED_CT_ARG("ACTUAL_VC2_SENDER_CHANNELS");
// VC boundary derivation from actual counts (replaces old >= 9 heuristic)
constexpr size_t MAX_NUM_SENDER_CHANNELS_VC0 = ACTUAL_VC0_SENDER_CHANNELS;
constexpr size_t MAX_NUM_SENDER_CHANNELS_VC1 = ACTUAL_VC1_SENDER_CHANNELS;
constexpr size_t MAX_NUM_SENDER_CHANNELS_VC2 = ACTUAL_VC2_SENDER_CHANNELS;
constexpr size_t VC1_LOCAL_CHANNEL_START = ACTUAL_VC0_SENDER_CHANNELS;
constexpr size_t VC2_LOCAL_CHANNEL_START = ACTUAL_VC0_SENDER_CHANNELS + ACTUAL_VC1_SENDER_CHANNELS;

// The shared sender free-slots table is fabric-flat: every router uses the same host-assigned VC base
// offsets, so a downstream lookup can resolve another router's register through this router's table.
// This router's own arrays stay compact (VC*_LOCAL_CHANNEL_START); the two index spaces convert
// through fabric_position_for_compact_sender.
constexpr size_t VC1_FABRIC_POSITION_START = NAMED_CT_ARG("VC1_FABRIC_POSITION_START");
constexpr size_t VC2_FABRIC_POSITION_START = NAMED_CT_ARG("VC2_FABRIC_POSITION_START");

// A channel's fabric position in the shared table, from this router's compact channel index.
constexpr size_t fabric_position_for_compact_sender(size_t compact_index) {
    if (compact_index < ACTUAL_VC0_SENDER_CHANNELS) {
        return compact_index;
    }
    if (compact_index < ACTUAL_VC0_SENDER_CHANNELS + ACTUAL_VC1_SENDER_CHANNELS) {
        return VC1_FABRIC_POSITION_START + (compact_index - ACTUAL_VC0_SENDER_CHANNELS);
    }
    return VC2_FABRIC_POSITION_START + (compact_index - ACTUAL_VC0_SENDER_CHANNELS - ACTUAL_VC1_SENDER_CHANNELS);
}

// The inverse: this router's compact channel index at a fabric position in the shared table.
constexpr size_t compact_sender_for_fabric_position(size_t position) {
    if (position < VC1_FABRIC_POSITION_START) {
        return position;
    }
    if (position < VC2_FABRIC_POSITION_START) {
        return ACTUAL_VC0_SENDER_CHANNELS + (position - VC1_FABRIC_POSITION_START);
    }
    return ACTUAL_VC0_SENDER_CHANNELS + ACTUAL_VC1_SENDER_CHANNELS + (position - VC2_FABRIC_POSITION_START);
}

// The free-slots stream register of each sender channel, by fabric position (the host's
// SENDER_CHANNEL_<p>_FREE_SLOTS_STREAM_ID: the table is the same on every router, so a router can name a downstream
// router's register).
constexpr std::array<uint32_t, SENDER_CHANNEL_POSITIONS> sender_free_slots_streams_positions_ = {
    sender_channel_0_free_slots_stream_id,
    sender_channel_1_free_slots_stream_id,
    sender_channel_2_free_slots_stream_id,
    sender_channel_3_free_slots_stream_id,
    sender_channel_4_free_slots_stream_id,
    sender_channel_5_free_slots_stream_id,
    sender_channel_6_free_slots_stream_id,
    sender_channel_7_free_slots_stream_id,
    sender_channel_8_free_slots_stream_id,
    sender_channel_9_free_slots_stream_id,
    sender_channel_10_free_slots_stream_id,
    sender_channel_11_free_slots_stream_id,
    sender_channel_12_free_slots_stream_id,
    sender_channel_13_free_slots_stream_id};
constexpr std::array<uint32_t, MAX_NUM_SENDER_CHANNELS> sender_free_slots_streams =
    take_first_n_elements<MAX_NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, uint32_t>(
        sender_free_slots_streams_positions_);

// This router's local copy of each downstream router's free slots, by VC that forwards to routers (VC0, VC1) and by
// downstream entry (the host's compact order: VC<n>_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_<entry + 1>_STREAM_ID).
constexpr std::array<std::array<uint32_t, NUM_ROUTER_CARDINAL_DIRECTIONS>, 3> local_downstream_credit_streams = {{
    {vc_0_free_slots_from_downstream_edge_1_stream_id,
     vc_0_free_slots_from_downstream_edge_2_stream_id,
     vc_0_free_slots_from_downstream_edge_3_stream_id,
     vc_0_free_slots_from_downstream_edge_4_stream_id},
    {vc_1_free_slots_from_downstream_edge_1_stream_id,
     vc_1_free_slots_from_downstream_edge_2_stream_id,
     vc_1_free_slots_from_downstream_edge_3_stream_id,
     vc_1_free_slots_from_downstream_edge_4_stream_id},
    {vc_2_free_slots_from_downstream_edge_1_stream_id,
     vc_2_free_slots_from_downstream_edge_2_stream_id,
     vc_2_free_slots_from_downstream_edge_3_stream_id,
     vc_2_free_slots_from_downstream_edge_4_stream_id},
}};

// Does this router service a channel at this fabric position?
constexpr bool services_fabric_position(size_t position) {
    if (position < VC1_FABRIC_POSITION_START) {
        return position < ACTUAL_VC0_SENDER_CHANNELS;
    }
    if (position < VC2_FABRIC_POSITION_START) {
        return position < VC1_FABRIC_POSITION_START + ACTUAL_VC1_SENDER_CHANNELS;
    }
    return position < VC2_FABRIC_POSITION_START + ACTUAL_VC2_SENDER_CHANNELS;
}

// ============================================================================
// Downstream tensix connections
// ============================================================================
constexpr uint32_t num_ds_or_local_tensix_connections = NAMED_CT_ARG("NUM_DS_OR_LOCAL_TENSIX_CONNECTIONS");

// ============================================================================
// Main configuration
// ============================================================================
constexpr size_t NUM_SENDER_CHANNELS = NAMED_CT_ARG("NUM_SENDER_CHANNELS");
constexpr size_t NUM_RECEIVER_CHANNELS = NAMED_CT_ARG("NUM_RECEIVER_CHANNELS");
constexpr size_t NUM_DOWNSTREAM_CHANNELS = NAMED_CT_ARG("NUM_DOWNSTREAM_CHANNELS");
constexpr size_t NUM_DOWNSTREAM_SENDERS_VC0 = router_shape.downstreams_vc0;
constexpr size_t NUM_DOWNSTREAM_SENDERS_VC1 = router_shape.downstreams_vc1;
constexpr size_t NUM_DOWNSTREAM_SENDERS_VC2 = router_shape.downstreams_vc2;
constexpr bool vc2_forwards = router_shape.vc2_forwards;
constexpr bool wait_for_host_signal = NAMED_CT_ARG("WAIT_FOR_HOST_SIGNAL");

static_assert(
    NUM_RECEIVER_CHANNELS <= NUM_SENDER_CHANNELS,
    "NUM_RECEIVER_CHANNELS must be less than or equal to NUM_SENDER_CHANNELS");
static_assert(
    NUM_RECEIVER_CHANNELS <= MAX_NUM_RECEIVER_CHANNELS,
    "NUM_RECEIVER_CHANNELS must be less than or equal to MAX_NUM_RECEIVER_CHANNELS");
static_assert(
    NUM_SENDER_CHANNELS <= MAX_NUM_SENDER_CHANNELS,
    "NUM_SENDER_CHANNELS must be less than or equal to MAX_NUM_SENDER_CHANNELS");
static_assert(wait_for_host_signal == 0 || wait_for_host_signal == 1, "wait_for_host_signal must be 0 or 1");

constexpr uint32_t SWITCH_INTERVAL =
#ifndef DEBUG_PRINT_ENABLED
    NAMED_CT_ARG("SWITCH_INTERVAL");
#else
    0;
#endif
constexpr bool fuse_receiver_flush_and_completion_ptr = NAMED_CT_ARG("FUSE_RECEIVER_FLUSH_AND_COMPLETION_PTR");
constexpr bool enable_deadlock_avoidance = NAMED_CT_ARG("ENABLE_DEADLOCK_AVOIDANCE");
constexpr bool enable_speedy_vc0 = NAMED_CT_ARG("ENABLE_SPEEDY_VC0") != 0;
constexpr bool is_intermesh_router = NAMED_CT_ARG("IS_INTERMESH_ROUTER");
constexpr bool is_handshake_sender = NAMED_CT_ARG("IS_HANDSHAKE_SENDER") != 0;
constexpr size_t handshake_addr = NAMED_CT_ARG("HANDSHAKE_ADDR");

static_assert(fuse_receiver_flush_and_completion_ptr == 1, "fuse_receiver_flush_and_completion_ptr must be 0");

constexpr size_t VC0_RECEIVER_CHANNEL = 0;
constexpr size_t VC1_RECEIVER_CHANNEL = 1;
// VC2 receiver is after VC0 (and VC1 if active). For single-hop, the receiver writes locally.
constexpr size_t VC2_RECEIVER_CHANNEL = (ACTUAL_VC1_SENDER_CHANNELS > 0) ? 2 : 1;

// Doesn't REALLY matter but for consistency I picked the next available ID
constexpr size_t worker_info_offset_past_connection_semaphore = 32;

// the size of one of the buffers within a sender channel
// For example if `channel_buffer_size` = 4k, with `SENDER_NUM_BUFFERS` = 2
// then the total amount of buffering for that channel is 8k.
// This `channel_buffer_size` includes packet headers in the size.
// This should be renamed to channel_slot_size_bytes to avoid confusion/ambiguity:
//   "is it the payload size or does it include the packet header size?"
constexpr size_t channel_buffer_size = NAMED_CT_ARG("CHANNEL_BUFFER_SIZE");
constexpr bool fabric_tensix_extension_mux_mode = NAMED_CT_ARG("FABRIC_TENSIX_EXTENSION_MUX_MODE");
constexpr bool skip_src_ch_id_update = fabric_tensix_extension_mux_mode;

constexpr bool ENABLE_FIRST_LEVEL_ACK_VC0 = NAMED_CT_ARG("ENABLE_FIRST_LEVEL_ACK_VC0");
constexpr bool ENABLE_FIRST_LEVEL_ACK_VC1 = NAMED_CT_ARG("ENABLE_FIRST_LEVEL_ACK_VC1");
constexpr bool ENABLE_FIRST_LEVEL_ACK_VC2 = NAMED_CT_ARG("ENABLE_FIRST_LEVEL_ACK_VC2");

// Per-VC features, indexed by VC, as the host sets them (one arg or define per VC: MAX_NUM_VCS entries each).
static_assert(MAX_NUM_VCS == 3, "the per-VC features below list one host arg per VC");
// Whether this router is configured for the VC: VC0 always; VC1 and VC2 where the host's mode gives it the VC
// (FABRIC_2D_VC1_SERVICED / FABRIC_2D_VC2_SERVICED). Configuration only: channel trimming is per channel ("serviced").
// runs_vc (router_common.hpp) combines both and is this array's only reader.
constexpr std::array<bool, MAX_NUM_VCS> is_vc_configured = {
    true,
#if defined(FABRIC_2D_VC1_SERVICED)
    true,
#else
    false,
#endif
#if defined(FABRIC_2D_VC2_SERVICED)
    true,
#else
    false,
#endif
};
// Whether the VC's packets are first-level acked: the sender credits a slot to its producer when the remote receiver
// acks the packet's arrival, rather than at its completion (ENABLE_FIRST_LEVEL_ACK_VC<n>).
constexpr std::array<bool, MAX_NUM_VCS> is_vc_first_level_ack_enabled = {
    ENABLE_FIRST_LEVEL_ACK_VC0, ENABLE_FIRST_LEVEL_ACK_VC1, ENABLE_FIRST_LEVEL_ACK_VC2};
// The VC's receiver channel's index in the host's per-receiver-channel arrays (on both routers of a link).
constexpr std::array<size_t, MAX_NUM_VCS> receiver_channel_by_vc = {
    VC0_RECEIVER_CHANNEL, VC1_RECEIVER_CHANNEL, VC2_RECEIVER_CHANNEL};
// Whether the VC's receiver channel forwards onto VC1's downstream routers here (crossover, on an intermesh router:
// FABRIC_2D_VC0_CROSSOVER_TO_VC1, VC2_CROSSOVER_TO_VC1); VC1's forwards on VC1.
constexpr std::array<bool, MAX_NUM_VCS> is_vc_crossover_to_vc1 = {
#if defined(FABRIC_2D_VC0_CROSSOVER_TO_VC1)
    true,
#else
    false,
#endif
    false,
    NAMED_CT_ARG("VC2_CROSSOVER_TO_VC1") != 0};
constexpr bool ENABLE_RISC_CPU_DATA_CACHE = NAMED_CT_ARG("ENABLE_RISC_CPU_DATA_CACHE");
constexpr size_t VC0_DOWNSTREAM_EDM_SIZE = NAMED_CT_ARG("VC0_DOWNSTREAM_EDM_SIZE");
constexpr size_t VC1_DOWNSTREAM_EDM_SIZE = NAMED_CT_ARG("VC1_DOWNSTREAM_EDM_SIZE");
constexpr size_t VC2_DOWNSTREAM_EDM_SIZE = NAMED_CT_ARG_OR("VC2_DOWNSTREAM_EDM_SIZE", 0);
// Remote channel info (always available; 0 when inactive)
constexpr size_t remote_worker_sender_channel = NAMED_CT_ARG("REMOTE_WORKER_SENDER_CHANNEL");

// UDM mode (always available; 0 when inactive)
constexpr bool udm_mode = router_shape.udm_mode;
constexpr uint32_t LOCAL_RELAY_NUM_BUFFERS = NAMED_CT_ARG("LOCAL_RELAY_NUM_BUFFERS");

// ============================================================================
// Channel allocations (positional args, starting at index 0)
// ============================================================================
constexpr size_t CHANNEL_ALLOCATIONS_IDX = 0;

using channel_allocs = ChannelAllocations<CHANNEL_ALLOCATIONS_IDX, NUM_SENDER_CHANNELS, NUM_RECEIVER_CHANNELS>;

constexpr std::array<size_t, NUM_SENDER_CHANNELS> SENDER_TO_ENTRY_IDX = channel_allocs::sender_channel_to_entry_index;
constexpr std::array<size_t, NUM_RECEIVER_CHANNELS> RECEIVER_TO_ENTRY_IDX =
    channel_allocs::receiver_channel_to_entry_index;

// Remote channel allocations (after local channels + marker)
constexpr size_t REMOTE_CHANNEL_START_MARKER_IDX = CHANNEL_ALLOCATIONS_IDX + channel_allocs::GET_NUM_ARGS_CONSUMED();
static_assert(
    get_compile_time_arg_val(REMOTE_CHANNEL_START_MARKER_IDX) == 0xabaddad6,
    "Remote channel start marker not found. This implies some arguments were misaligned between host and device. "
    "Double check the CT args.");

constexpr size_t REMOTE_CHANNEL_ALLOCATIONS_IDX = REMOTE_CHANNEL_START_MARKER_IDX + 1;
using eth_remote_channel_allocs = ChannelAllocations<REMOTE_CHANNEL_ALLOCATIONS_IDX, 0, NUM_RECEIVER_CHANNELS>;

constexpr std::array<size_t, NUM_RECEIVER_CHANNELS> REMOTE_RECEIVER_TO_ENTRY_IDX =
    eth_remote_channel_allocs::receiver_channel_to_entry_index;

// Downstream sender num buffers (after remote channel allocations + marker)
constexpr size_t DOWNSTREAM_SENDER_NUM_BUFFERS_SPECIAL_TAG_IDX =
    REMOTE_CHANNEL_ALLOCATIONS_IDX + eth_remote_channel_allocs::GET_NUM_ARGS_CONSUMED();
static_assert(
    get_compile_time_arg_val(DOWNSTREAM_SENDER_NUM_BUFFERS_SPECIAL_TAG_IDX) == 0xabaddad7,
    "DOWNSTREAM_SENDER_NUM_BUFFERS_SPECIAL_TAG_IDX not found. This implies some arguments were misaligned between host "
    "and device. Double check the CT args.");

// Downstream sender num buffers comes after channel mappings
// Sized to MAX_NUM_RECEIVER_CHANNELS (one per VC) to match host side array
constexpr size_t DOWNSTREAM_SENDER_NUM_BUFFERS_IDX = DOWNSTREAM_SENDER_NUM_BUFFERS_SPECIAL_TAG_IDX + 1;
constexpr std::array<size_t, MAX_NUM_RECEIVER_CHANNELS> DOWNSTREAM_SENDER_NUM_BUFFERS_ARRAY =
    fill_array_with_next_n_args<size_t, DOWNSTREAM_SENDER_NUM_BUFFERS_IDX, MAX_NUM_RECEIVER_CHANNELS>();
// TODO: remove DOWNSTREAM_SENDER_NUM_BUFFERS and use TMP on downstream sender channels.
constexpr size_t DOWNSTREAM_SENDER_NUM_BUFFERS_VC0 = DOWNSTREAM_SENDER_NUM_BUFFERS_ARRAY[0];
constexpr size_t DOWNSTREAM_SENDER_NUM_BUFFERS_VC1 = DOWNSTREAM_SENDER_NUM_BUFFERS_ARRAY[1];

constexpr size_t ANOTHER_SPECIAL_TAG_2 = 0xabaddad9;
constexpr size_t ANOTHER_SPECIAL_TAG_2_IDX = DOWNSTREAM_SENDER_NUM_BUFFERS_IDX + MAX_NUM_RECEIVER_CHANNELS;
static_assert(
    get_compile_time_arg_val(ANOTHER_SPECIAL_TAG_2_IDX) == ANOTHER_SPECIAL_TAG_2,
    "ANOTHER_SPECIAL_TAG_2 not found. This implies some arguments were misaligned between host and device. Double "
    "check the CT args.");

// ============================================================================
// Sender channel connection info addresses (named args)
// ============================================================================
constexpr size_t local_sender_channel_0_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_0_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_1_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_1_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_2_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_2_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_3_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_3_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_4_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_4_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_5_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_5_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_6_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_6_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_7_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_7_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_8_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_8_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_9_connection_info_addr = NAMED_CT_ARG("LOCAL_SENDER_CH_9_CONN_INFO_ADDR");
constexpr size_t local_sender_channel_10_connection_info_addr = NAMED_CT_ARG_OR("LOCAL_SENDER_CH_10_CONN_INFO_ADDR", 0);
constexpr size_t local_sender_channel_11_connection_info_addr = NAMED_CT_ARG_OR("LOCAL_SENDER_CH_11_CONN_INFO_ADDR", 0);
constexpr size_t local_sender_channel_12_connection_info_addr = NAMED_CT_ARG_OR("LOCAL_SENDER_CH_12_CONN_INFO_ADDR", 0);
constexpr size_t local_sender_channel_13_connection_info_addr = NAMED_CT_ARG_OR("LOCAL_SENDER_CH_13_CONN_INFO_ADDR", 0);
// The same, by channel: each sender channel's connection info (its worker's location, the read counter a disconnected
// worker's credits go to), in L1 at compile-time addresses.
constexpr std::array<size_t, SENDER_CHANNEL_POSITIONS> sender_connection_info_addrs_positions_ = {
    local_sender_channel_0_connection_info_addr,
    local_sender_channel_1_connection_info_addr,
    local_sender_channel_2_connection_info_addr,
    local_sender_channel_3_connection_info_addr,
    local_sender_channel_4_connection_info_addr,
    local_sender_channel_5_connection_info_addr,
    local_sender_channel_6_connection_info_addr,
    local_sender_channel_7_connection_info_addr,
    local_sender_channel_8_connection_info_addr,
    local_sender_channel_9_connection_info_addr,
    local_sender_channel_10_connection_info_addr,
    local_sender_channel_11_connection_info_addr,
    local_sender_channel_12_connection_info_addr,
    local_sender_channel_13_connection_info_addr};
constexpr std::array<size_t, MAX_NUM_SENDER_CHANNELS> sender_connection_info_addrs =
    take_first_n_elements<MAX_NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, size_t>(
        sender_connection_info_addrs_positions_);
// Each worker channel's connection semaphore (0 for any other channel), at a compile-time address: the router reads it
// every pass.
constexpr std::array<size_t, SENDER_CHANNEL_POSITIONS> worker_connection_semaphore_addrs_positions_ = {
    NAMED_CT_ARG("SENDER_CH_0_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG("SENDER_CH_1_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG("SENDER_CH_2_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG("SENDER_CH_3_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG("SENDER_CH_4_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG("SENDER_CH_5_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG("SENDER_CH_6_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG("SENDER_CH_7_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG("SENDER_CH_8_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG("SENDER_CH_9_WORKER_CONNECTION_SEMAPHORE_ADDR"),
    NAMED_CT_ARG_OR("SENDER_CH_10_WORKER_CONNECTION_SEMAPHORE_ADDR", 0),
    NAMED_CT_ARG_OR("SENDER_CH_11_WORKER_CONNECTION_SEMAPHORE_ADDR", 0),
    NAMED_CT_ARG_OR("SENDER_CH_12_WORKER_CONNECTION_SEMAPHORE_ADDR", 0),
    NAMED_CT_ARG_OR("SENDER_CH_13_WORKER_CONNECTION_SEMAPHORE_ADDR", 0)};
constexpr std::array<size_t, MAX_NUM_SENDER_CHANNELS> worker_connection_semaphore_addrs =
    take_first_n_elements<MAX_NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, size_t>(
        worker_connection_semaphore_addrs_positions_);

// ============================================================================
// Status pointers
// ============================================================================
// TODO: CONVERT TO SEMAPHORE
constexpr uint32_t termination_signal_addr = NAMED_CT_ARG("TERMINATION_SIGNAL_ADDR");
constexpr uint32_t edm_local_sync_ptr_addr = wait_for_host_signal ? NAMED_CT_ARG("EDM_LOCAL_SYNC_PTR_ADDR") : 0;
constexpr uint32_t edm_local_tensix_sync_ptr_addr = NAMED_CT_ARG("EDM_LOCAL_TENSIX_SYNC_PTR_ADDR");
constexpr uint32_t edm_status_ptr_addr = NAMED_CT_ARG("EDM_STATUS_PTR_ADDR");

// for blackhole we need to disable the noc flush in inline writes to L1 for better perf. For wormhole this flag is not
// used.
constexpr bool enable_read_counter_update_noc_flush = false;
constexpr uint32_t notify_worker_of_read_counter_update_src_address =
    NAMED_CT_ARG("NOTIFY_WORKER_OF_READ_COUNTER_UPDATE_SRC_ADDR");

// ============================================================================
// Channel servicing flags
// ============================================================================
// Whether a sender channel position takes a worker: the first sender channel of each VC whose routing mode has a worker
// (SENDER_CH_<i>_IS_WORKER_CHANNEL; erisc_datamover_builder.cpp), whether or not trimming services it.
constexpr std::array<bool, SENDER_CHANNEL_POSITIONS> is_sender_channel_worker_positions_ = {
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_0_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_1_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_2_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_3_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_4_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_5_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_6_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_7_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_8_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_9_IS_WORKER_CHANNEL")),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_10_IS_WORKER_CHANNEL", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_11_IS_WORKER_CHANNEL", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_12_IS_WORKER_CHANNEL", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_13_IS_WORKER_CHANNEL", 0)),
};
constexpr std::array<bool, MAX_NUM_SENDER_CHANNELS> is_sender_channel_worker =
    take_first_n_elements<MAX_NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, bool>(is_sender_channel_worker_positions_);
constexpr std::array<bool, SENDER_CHANNEL_POSITIONS> is_sender_channel_serviced_positions_ = {
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_0_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_1_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_2_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_3_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_4_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_5_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_6_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_7_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_8_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_SENDER_CHANNEL_9_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG_OR("IS_SENDER_CHANNEL_10_SERVICED", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("IS_SENDER_CHANNEL_11_SERVICED", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("IS_SENDER_CHANNEL_12_SERVICED", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("IS_SENDER_CHANNEL_13_SERVICED", 0)),
};
constexpr std::array<bool, MAX_NUM_SENDER_CHANNELS> is_sender_channel_serviced =
    take_first_n_elements<MAX_NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, bool>(
        is_sender_channel_serviced_positions_);
constexpr std::array<bool, MAX_NUM_RECEIVER_CHANNELS> is_receiver_channel_serviced = {
    static_cast<bool>(NAMED_CT_ARG("IS_RECEIVER_CHANNEL_0_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_RECEIVER_CHANNEL_1_SERVICED")),
    static_cast<bool>(NAMED_CT_ARG("IS_RECEIVER_CHANNEL_2_SERVICED")),
};
constexpr bool any_sender_channel_serviced = []() {
    for (bool serviced : is_sender_channel_serviced) {
        if (serviced) {
            return true;
        }
    }
    return false;
}();
constexpr bool any_receiver_channel_serviced = []() {
    for (bool serviced : is_receiver_channel_serviced) {
        if (serviced) {
            return true;
        }
    }
    return false;
}();

// Trimming-aware downstream connection open gates, resolved by the builder (which knows the VC1
// mode). VC1 opens follow receiver 0 on VC0→VC1 crossover routers and receiver 1 on VC1-serviced
// routers — receiver 1 is legitimately trimmed on crossover routers even when VC1 traffic flows.
constexpr bool open_downstream_vc0_connections = static_cast<bool>(NAMED_CT_ARG("OPEN_DOWNSTREAM_VC0_CONNECTIONS"));
constexpr bool open_downstream_vc1_connections = static_cast<bool>(NAMED_CT_ARG("OPEN_DOWNSTREAM_VC1_CONNECTIONS"));
constexpr bool open_downstream_vc2_connections =
    static_cast<bool>(NAMED_CT_ARG_OR("OPEN_DOWNSTREAM_VC2_CONNECTIONS", 0));

// Structural per-RISC role flags (2-erisc split), deliberately independent of trimming.
constexpr bool risc_services_sender_channels = static_cast<bool>(NAMED_CT_ARG("RISC_SERVICES_SENDER_CHANNELS"));
constexpr bool risc_services_receiver_channels = static_cast<bool>(NAMED_CT_ARG("RISC_SERVICES_RECEIVER_CHANNELS"));

// ============================================================================
// RISC configuration
// ============================================================================
constexpr bool enable_ethernet_handshake = NAMED_CT_ARG("ENABLE_ETHERNET_HANDSHAKE") != 0;
constexpr bool enable_context_switch = NAMED_CT_ARG("ENABLE_CONTEXT_SWITCH") != 0;
constexpr bool enable_interrupts = NAMED_CT_ARG("ENABLE_INTERRUPTS") != 0;
constexpr size_t sender_txq_id = NAMED_CT_ARG("SENDER_TXQ_ID");
constexpr size_t receiver_txq_id = NAMED_CT_ARG("RECEIVER_TXQ_ID");
// The TX queues' keepalive (ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT) while the router runs, in cycles; 0 keeps the firmware's.
constexpr uint32_t eth_txq_seq_update_timeout = NAMED_CT_ARG("ETH_TXQ_SEQ_UPDATE_TIMEOUT");
// EXPERIMENTAL (Blackhole): bypass the link's RX FEC decoder while the router runs, and the TX queues' resend timeout
// (ETH_TXQ_REMOTE_SEQ_TIMEOUT) in cycles, 0 keeping the firmware's. Both restored at teardown.
constexpr bool eth_fec_decoder_bypass = NAMED_CT_ARG("ETH_FEC_DECODER_BYPASS") != 0;
constexpr uint32_t eth_txq_resend_timeout = NAMED_CT_ARG("ETH_TXQ_RESEND_TIMEOUT");
constexpr bool multi_txq_enabled = sender_txq_id != receiver_txq_id;

// Whether a VC's receiver-to-sender ack and completion credits travel through L1 counters instead of
// stream registers. Multi-TXQ requires counters on every VC; express routing also needs them on VC1,
// since widening VC0 to five senders exhausts the 32 stream registers an ethernet core has.
//
// Selected per VC, and on host, so that VC0's stream assignments hold in every configuration.
constexpr bool vc0_uses_counter_credits = NAMED_CT_ARG("VC0_USES_COUNTER_CREDITS") != 0;
constexpr bool vc1_uses_counter_credits = NAMED_CT_ARG("VC1_USES_COUNTER_CREDITS") != 0;
constexpr bool vc2_uses_counter_credits = NAMED_CT_ARG("VC2_USES_COUNTER_CREDITS") != 0;
constexpr bool any_vc_uses_counter_credits =
    vc0_uses_counter_credits || vc1_uses_counter_credits || vc2_uses_counter_credits;

// Flat sender channels are laid out VC0, then VC1, then VC2.
constexpr size_t vc_of_sender_channel(size_t sender_channel) {
    if (sender_channel < VC1_LOCAL_CHANNEL_START) {
        return 0;
    }
    if (sender_channel < VC2_LOCAL_CHANNEL_START) {
        return 1;
    }
    return 2;
}

constexpr bool sender_channel_uses_counter_credits(size_t sender_channel) {
    switch (vc_of_sender_channel(sender_channel)) {
        case 0: return vc0_uses_counter_credits;
        case 1: return vc1_uses_counter_credits;
        default: return vc2_uses_counter_credits;
    }
}

// Credits only ever flow back within the same VC, so both ends must resolve to the same VC before
// reading the plan. The receiver index is NOT the VC id: VC2's receiver densifies onto index 1 when
// VC1 has no senders, so asking the plan for "channel 1" there would hand VC2 whatever VC1 chose and
// leave its sender listening on the other transport.
constexpr size_t vc_of_receiver_channel(size_t receiver_channel) {
    if (ACTUAL_VC2_SENDER_CHANNELS > 0 && receiver_channel == VC2_RECEIVER_CHANNEL) {
        return 2;
    }
    return receiver_channel;
}

constexpr bool receiver_channel_uses_counter_credits(size_t receiver_channel) {
    switch (vc_of_receiver_channel(receiver_channel)) {
        case 0: return vc0_uses_counter_credits;
        case 1: return vc1_uses_counter_credits;
        default: return vc2_uses_counter_credits;
    }
}

// A VC whose two ends pick different transports cannot return credits at all: the receiver writes
// one mechanism and the sender polls the other, the sender's slots never free, and the link wedges
// with no error. Cheap to state, and the failure it catches is a silent hang.
static_assert(
    ACTUAL_VC0_SENDER_CHANNELS == 0 ||
        sender_channel_uses_counter_credits(0) == receiver_channel_uses_counter_credits(VC0_RECEIVER_CHANNEL),
    "VC0 sender and receiver disagree on credit transport");
static_assert(
    ACTUAL_VC1_SENDER_CHANNELS == 0 || sender_channel_uses_counter_credits(VC1_LOCAL_CHANNEL_START) ==
                                           receiver_channel_uses_counter_credits(VC1_RECEIVER_CHANNEL),
    "VC1 sender and receiver disagree on credit transport");
static_assert(
    ACTUAL_VC2_SENDER_CHANNELS == 0 || sender_channel_uses_counter_credits(VC2_LOCAL_CHANNEL_START) ==
                                           receiver_channel_uses_counter_credits(VC2_RECEIVER_CHANNEL),
    "VC2 sender and receiver disagree on credit transport");

constexpr size_t iterations_between_ctx_switch_and_teardown_checks =
    NAMED_CT_ARG("ITERATIONS_BETWEEN_CTX_SWITCH_AND_TEARDOWN_CHECKS");
constexpr size_t is_2d_fabric = NAMED_CT_ARG("IS_2D_FABRIC");
constexpr size_t my_direction = NAMED_CT_ARG("MY_DIRECTION");
constexpr size_t num_eth_ports = NAMED_CT_ARG("NUM_ETH_PORTS");

// If true, the sender channel will spin inside send_next_data until the eth_txq is not busy, rather than checking
// eth_txq_is_busy() being false as a prerequisite for sending the next packet
constexpr bool ETH_TXQ_SPIN_WAIT_SEND_NEXT_DATA = NAMED_CT_ARG("ETH_TXQ_SPIN_WAIT_SEND_NEXT_DATA") != 0;
constexpr bool ETH_TXQ_SPIN_WAIT_RECEIVER_SEND_COMPLETION_ACK =
    NAMED_CT_ARG("ETH_TXQ_SPIN_WAIT_RECEIVER_SEND_COMPLETION_ACK") != 0;

constexpr size_t DEFAULT_NUM_ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD =
    NAMED_CT_ARG("DEFAULT_NUM_ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD");

// Context switch timeouts
constexpr size_t DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT =
#ifndef DEBUG_PRINT_ENABLED
    NAMED_CT_ARG("DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT");
#else
    128;
#endif
constexpr bool IDLE_CONTEXT_SWITCHING = NAMED_CT_ARG("IDLE_CONTEXT_SWITCHING") != 0;

constexpr size_t MY_ETH_CHANNEL = NAMED_CT_ARG("MY_ETH_CHANNEL");

constexpr size_t MY_ERISC_ID = NAMED_CT_ARG("MY_ERISC_ID");
constexpr size_t NUM_ACTIVE_ERISCS = NAMED_CT_ARG("NUM_ACTIVE_ERISCS");
static_assert(MY_ERISC_ID < NUM_ACTIVE_ERISCS, "MY_ERISC_ID must be less than NUM_ACTIVE_ERISCS");

constexpr bool FORCE_ALL_PATHS_TO_USE_SAME_NOC = NAMED_CT_ARG("FORCE_ALL_PATHS_TO_USE_SAME_NOC") != 0;

constexpr bool is_intermesh_router_on_edge = NAMED_CT_ARG("IS_INTERMESH_ROUTER_ON_EDGE") != 0;
constexpr bool is_intramesh_router_on_edge = NAMED_CT_ARG("IS_INTRAMESH_ROUTER_ON_EDGE") != 0;

// ============================================================================
// 2D action-map routing
// ============================================================================
// Every 2D router decodes destination-major action maps -- there is one 2D codec, so this is keyed on
// FABRIC_2D rather than on express enablement. The #else arm exists for 1D builds, which get neither
// the shape nor the ingress CT args.
#if defined(FABRIC_2D)
constexpr size_t MESH_Y_SIZE = NAMED_CT_ARG("MESH_Y_SIZE");
constexpr size_t MESH_X_SIZE = NAMED_CT_ARG("MESH_X_SIZE");
static_assert(MESH_Y_SIZE > 0 && MESH_X_SIZE > 0, "2D router mesh dimensions must be nonzero");
static_assert(
    MESH_Y_SIZE + MESH_X_SIZE <= sizeof(PACKET_HEADER_TYPE::route_buffer),
    "2D router mesh action map must fit in the configured packet header");
// The landing intercept is keyed per receiver channel, not per kernel: a boundary-facing router's
// intrachip channels carry intramesh egress traffic that must not be re-encoded.
constexpr std::array<bool, MAX_NUM_RECEIVER_CHANNELS> receiver_channel_is_intermesh_ingress = {
    static_cast<bool>(NAMED_CT_ARG("IS_RECEIVER_CHANNEL_0_INTERMESH_INGRESS")),
    static_cast<bool>(NAMED_CT_ARG("IS_RECEIVER_CHANNEL_1_INTERMESH_INGRESS")),
    static_cast<bool>(NAMED_CT_ARG("IS_RECEIVER_CHANNEL_2_INTERMESH_INGRESS"))};

// VC2 over the domain's mesh: this chip's place in it, and the router on this chip facing each domain direction
constexpr bool vc2_domain = has_named_ct_arg("VC2_DOMAIN_Y_SIZE");
constexpr uint32_t VC2_DOMAIN_Y = NAMED_CT_ARG_OR("VC2_DOMAIN_Y", 0);
constexpr uint32_t VC2_DOMAIN_X = NAMED_CT_ARG_OR("VC2_DOMAIN_X", 0);
constexpr uint32_t VC2_DOMAIN_Y_SIZE = NAMED_CT_ARG_OR("VC2_DOMAIN_Y_SIZE", 0);
constexpr uint32_t VC2_DOMAIN_X_SIZE = NAMED_CT_ARG_OR("VC2_DOMAIN_X_SIZE", 0);
constexpr auto VC2_DOMAIN_FACING = static_cast<tt::tt_fabric::eth_chan_directions>(
    NAMED_CT_ARG_OR("VC2_DOMAIN_FACING", tt::tt_fabric::eth_chan_directions::COUNT));
constexpr bool VC2_DOMAIN_TRANSLATES = NAMED_CT_ARG_OR("VC2_DOMAIN_TRANSLATES", 0) != 0;
static_assert(
    VC2_DOMAIN_Y_SIZE + VC2_DOMAIN_X_SIZE <= sizeof(PACKET_HEADER_TYPE::route_buffer),
    "the domain's action map must fit in the configured packet header");
// a domain action's direction bits as this chip's routers'
constexpr std::array<uint8_t, 16> vc2_domain_routers = [] {
    constexpr uint32_t routers = NAMED_CT_ARG_OR("VC2_DOMAIN_ROUTERS", 0x5555);
    std::array<uint8_t, 16> out{};
    for (uint32_t mask = 0; mask < out.size(); ++mask) {
        for (uint32_t d = 0; d < 4; ++d) {
            const uint32_t local = (routers >> (4 * d)) & 0xF;
            if ((mask >> d) & 1 && local < tt::tt_fabric::eth_chan_directions::COUNT) {
                out[mask] |= 1u << local;
            }
        }
    }
    return out;
}();
#else
constexpr size_t MESH_Y_SIZE = 0;
constexpr size_t MESH_X_SIZE = 0;
constexpr std::array<bool, MAX_NUM_RECEIVER_CHANNELS> receiver_channel_is_intermesh_ingress = {false, false, false};
constexpr bool vc2_domain = false;
#endif

// ============================================================================
// Sender channel per-channel arrays
// Arrays are sized to NUM_SENDER_CHANNELS, built from MAX-sized intermediaries.
// ============================================================================
static constexpr std::array<bool, SENDER_CHANNEL_POSITIONS> sender_ch_live_check_skip_all_ = {
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_0_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_1_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_2_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_3_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_4_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_5_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_6_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_7_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_8_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_9_LIVE_CHECK_SKIP")),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_10_LIVE_CHECK_SKIP", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_11_LIVE_CHECK_SKIP", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_12_LIVE_CHECK_SKIP", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_13_LIVE_CHECK_SKIP", 0)),
};
constexpr std::array<bool, NUM_SENDER_CHANNELS> sender_ch_live_check_skip =
    take_first_n_elements<NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, bool>(sender_ch_live_check_skip_all_);

static constexpr std::array<bool, SENDER_CHANNEL_POSITIONS> sender_ch_wait_static_connection_all_ = {
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_0_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_1_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_2_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_3_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_4_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_5_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_6_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_7_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_8_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_9_WAIT_STATIC_CONNECTION")),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_10_WAIT_STATIC_CONNECTION", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_11_WAIT_STATIC_CONNECTION", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_12_WAIT_STATIC_CONNECTION", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_13_WAIT_STATIC_CONNECTION", 0)),
};
constexpr std::array<bool, NUM_SENDER_CHANNELS> sender_ch_wait_static_connection =
    take_first_n_elements<NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, bool>(sender_ch_wait_static_connection_all_);

// A channel is a "traffic injection channel" if it is a sender channel that is adding *new*
// traffic to this dimension/ring. Examples include channels service worker traffic and
// sender channels that receive traffic from a "turn" (e.g. an EAST channel receiving traffic from NORTH)
// This attribute is necessary to support bubble flow control.
static constexpr std::array<bool, SENDER_CHANNEL_POSITIONS> sender_channel_is_traffic_injection_channel_all_ = {
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_0_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_1_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_2_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_3_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_4_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_5_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_6_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_7_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_8_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG("SENDER_CH_9_IS_INJECTION")),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_10_IS_INJECTION", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_11_IS_INJECTION", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_12_IS_INJECTION", 0)),
    static_cast<bool>(NAMED_CT_ARG_OR("SENDER_CH_13_IS_INJECTION", 0)),
};
constexpr std::array<bool, NUM_SENDER_CHANNELS> sender_channel_is_traffic_injection_channel =
    take_first_n_elements<NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, bool>(
        sender_channel_is_traffic_injection_channel_all_);
// Bubble flow control, per VC (VC0, VC1): free far-receiver slots an injection channel needs before it sends.
constexpr std::array<size_t, 2> BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS = {
    enable_deadlock_avoidance ? NAMED_CT_ARG("BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS_VC0") : 0,
    enable_deadlock_avoidance ? NAMED_CT_ARG("BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS_VC1") : 0};

static constexpr std::array<size_t, SENDER_CHANNEL_POSITIONS> sender_channel_ack_noc_ids_all_ = {
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_0_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_1_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_2_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_3_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_4_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_5_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_6_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_7_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_8_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("SENDER_CH_9_ACK_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG_OR("SENDER_CH_10_ACK_NOC_ID", 0)),
    static_cast<size_t>(NAMED_CT_ARG_OR("SENDER_CH_11_ACK_NOC_ID", 0)),
    static_cast<size_t>(NAMED_CT_ARG_OR("SENDER_CH_12_ACK_NOC_ID", 0)),
    static_cast<size_t>(NAMED_CT_ARG_OR("SENDER_CH_13_ACK_NOC_ID", 0)),
};
constexpr std::array<size_t, NUM_SENDER_CHANNELS> sender_channel_ack_noc_ids =
    take_first_n_elements<NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, size_t>(sender_channel_ack_noc_ids_all_);

static constexpr std::array<uint8_t, SENDER_CHANNEL_POSITIONS> sender_channel_ack_cmd_buf_ids_all_ = {
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_0_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_1_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_2_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_3_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_4_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_5_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_6_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_7_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_8_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("SENDER_CH_9_ACK_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG_OR("SENDER_CH_10_ACK_CMD_BUF_ID", 0)),
    static_cast<uint8_t>(NAMED_CT_ARG_OR("SENDER_CH_11_ACK_CMD_BUF_ID", 0)),
    static_cast<uint8_t>(NAMED_CT_ARG_OR("SENDER_CH_12_ACK_CMD_BUF_ID", 0)),
    static_cast<uint8_t>(NAMED_CT_ARG_OR("SENDER_CH_13_ACK_CMD_BUF_ID", 0)),
};
constexpr std::array<uint8_t, NUM_SENDER_CHANNELS> sender_channel_ack_cmd_buf_ids =
    take_first_n_elements<NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, uint8_t>(sender_channel_ack_cmd_buf_ids_all_);

// ============================================================================
// Receiver channel per-channel arrays
// ============================================================================
static constexpr std::array<size_t, MAX_NUM_RECEIVER_CHANNELS> receiver_channel_forwarding_noc_ids_all_ = {
    static_cast<size_t>(NAMED_CT_ARG("RX_CH_0_FWD_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("RX_CH_1_FWD_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("RX_CH_2_FWD_NOC_ID")),
};
constexpr std::array<size_t, NUM_RECEIVER_CHANNELS> receiver_channel_forwarding_noc_ids =
    take_first_n_elements<NUM_RECEIVER_CHANNELS, MAX_NUM_RECEIVER_CHANNELS, size_t>(
        receiver_channel_forwarding_noc_ids_all_);

static constexpr std::array<uint8_t, MAX_NUM_RECEIVER_CHANNELS> receiver_channel_forwarding_data_cmd_buf_ids_all_ = {
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_0_FWD_DATA_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_1_FWD_DATA_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_2_FWD_DATA_CMD_BUF_ID")),
};
constexpr std::array<uint8_t, NUM_RECEIVER_CHANNELS> receiver_channel_forwarding_data_cmd_buf_ids =
    take_first_n_elements<NUM_RECEIVER_CHANNELS, MAX_NUM_RECEIVER_CHANNELS, uint8_t>(
        receiver_channel_forwarding_data_cmd_buf_ids_all_);

static constexpr std::array<uint8_t, MAX_NUM_RECEIVER_CHANNELS> receiver_channel_forwarding_sync_cmd_buf_ids_all_ = {
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_0_FWD_SYNC_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_1_FWD_SYNC_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_2_FWD_SYNC_CMD_BUF_ID")),
};
constexpr std::array<uint8_t, NUM_RECEIVER_CHANNELS> receiver_channel_forwarding_sync_cmd_buf_ids =
    take_first_n_elements<NUM_RECEIVER_CHANNELS, MAX_NUM_RECEIVER_CHANNELS, uint8_t>(
        receiver_channel_forwarding_sync_cmd_buf_ids_all_);

static constexpr std::array<size_t, MAX_NUM_RECEIVER_CHANNELS> receiver_channel_local_write_noc_ids_all_ = {
    static_cast<size_t>(NAMED_CT_ARG("RX_CH_0_LOCAL_WRITE_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("RX_CH_1_LOCAL_WRITE_NOC_ID")),
    static_cast<size_t>(NAMED_CT_ARG("RX_CH_2_LOCAL_WRITE_NOC_ID")),
};
constexpr std::array<size_t, NUM_RECEIVER_CHANNELS> receiver_channel_local_write_noc_ids =
    take_first_n_elements<NUM_RECEIVER_CHANNELS, MAX_NUM_RECEIVER_CHANNELS, size_t>(
        receiver_channel_local_write_noc_ids_all_);

static constexpr std::array<uint8_t, MAX_NUM_RECEIVER_CHANNELS> receiver_channel_local_write_cmd_buf_ids_all_ = {
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_0_LOCAL_WRITE_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_1_LOCAL_WRITE_CMD_BUF_ID")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_2_LOCAL_WRITE_CMD_BUF_ID")),
};
constexpr std::array<uint8_t, NUM_RECEIVER_CHANNELS> receiver_channel_local_write_cmd_buf_ids =
    take_first_n_elements<NUM_RECEIVER_CHANNELS, MAX_NUM_RECEIVER_CHANNELS, uint8_t>(
        receiver_channel_local_write_cmd_buf_ids_all_);

// ============================================================================
// Telemetry
// ============================================================================
constexpr bool ENABLE_FABRIC_TELEMETRY = static_cast<bool>(NAMED_CT_ARG("ENABLE_FABRIC_TELEMETRY"));

constexpr uint8_t FABRIC_TELEMETRY_STATS_MASK = static_cast<uint8_t>(NAMED_CT_ARG("FABRIC_TELEMETRY_STATS_MASK"));
constexpr bool FABRIC_TELEMETRY_ROUTER_STATE =
    ENABLE_FABRIC_TELEMETRY &&
    ((FABRIC_TELEMETRY_STATS_MASK & static_cast<uint8_t>(DynamicStatistics::ROUTER_STATE)) != 0);
constexpr bool FABRIC_TELEMETRY_BANDWIDTH =
    ENABLE_FABRIC_TELEMETRY &&
    ((FABRIC_TELEMETRY_STATS_MASK & static_cast<uint8_t>(DynamicStatistics::BANDWIDTH)) != 0);
constexpr bool FABRIC_TELEMETRY_HEARTBEAT_TX =
    ENABLE_FABRIC_TELEMETRY &&
    ((FABRIC_TELEMETRY_STATS_MASK & static_cast<uint8_t>(DynamicStatistics::HEARTBEAT_TX)) != 0);
constexpr bool FABRIC_TELEMETRY_HEARTBEAT_RX =
    ENABLE_FABRIC_TELEMETRY &&
    ((FABRIC_TELEMETRY_STATS_MASK & static_cast<uint8_t>(DynamicStatistics::HEARTBEAT_RX)) != 0);
constexpr bool FABRIC_TELEMETRY_ANY_DYNAMIC_STAT = FABRIC_TELEMETRY_ROUTER_STATE || FABRIC_TELEMETRY_BANDWIDTH ||
                                                   FABRIC_TELEMETRY_HEARTBEAT_TX || FABRIC_TELEMETRY_HEARTBEAT_RX;

constexpr PerfTelemetryRecorderType perf_telemetry_mode =
    static_cast<PerfTelemetryRecorderType>(NAMED_CT_ARG("PERF_TELEMETRY_MODE"));

constexpr size_t perf_telemetry_buffer_addr = NAMED_CT_ARG("PERF_TELEMETRY_BUFFER_ADDR");

// ============================================================================
// Code Profiling
// ============================================================================
constexpr uint32_t code_profiling_enabled_timers_bitfield = NAMED_CT_ARG("CODE_PROFILING_ENABLED_TIMERS");
constexpr size_t code_profiling_buffer_base_addr = NAMED_CT_ARG("CODE_PROFILING_BUFFER_ADDR");

// ============================================================================
// Multi-TXQ credit counters (always available; 0 when inactive)
// ============================================================================
constexpr size_t to_sender_remote_ack_counters_base_address = NAMED_CT_ARG("TO_SENDER_REMOTE_ACK_COUNTERS_BASE_ADDR");
constexpr size_t to_sender_remote_completion_counters_base_address =
    NAMED_CT_ARG("TO_SENDER_REMOTE_COMPLETION_COUNTERS_BASE_ADDR");

// To optimize for CPU bottleneck instructions, instead of sending acks individually, based on the specific credit
// addresses, the router instead will send all credits at once. This eliminates a handful of instructions per ack. This
// behaviour is completely safe when using these unbounded counter credits because the credits are unbounded unsigned
// counters. Any overflow materializes as a roll back to zero, and subtractions are safe with unsigned.
constexpr size_t to_senders_credits_base_address =
    std::min(to_sender_remote_ack_counters_base_address, to_sender_remote_completion_counters_base_address);

constexpr size_t local_receiver_ack_counters_base_address = NAMED_CT_ARG("LOCAL_RECEIVER_ACK_COUNTERS_BASE_ADDR");
constexpr size_t local_receiver_completion_counters_base_address =
    NAMED_CT_ARG("LOCAL_RECEIVER_COMPLETION_COUNTERS_BASE_ADDR");

constexpr size_t local_receiver_credits_base_address =
    std::min(local_receiver_ack_counters_base_address, local_receiver_completion_counters_base_address);
// the two arrays are contiguous in memory. so we take the size of the first and then double it
constexpr size_t total_number_of_receiver_to_sender_credit_num_bytes =
    (std::max(local_receiver_ack_counters_base_address, local_receiver_completion_counters_base_address) -
     local_receiver_credits_base_address) *
    2;
static_assert(
    align_power_of_2(total_number_of_receiver_to_sender_credit_num_bytes, ETH_WORD_SIZE_BYTES) ==
        total_number_of_receiver_to_sender_credit_num_bytes,
    "total_number_of_receiver_to_sender_credit_num_bytes must be aligned to ETH_WORD_SIZE_BYTES");

static_assert(
    !any_vc_uses_counter_credits || to_sender_remote_ack_counters_base_address != 0,
    "to_sender_remote_ack_counters_base_address must be valid");
static_assert(
    !any_vc_uses_counter_credits || to_sender_remote_completion_counters_base_address != 0,
    "to_sender_remote_completion_counters_base_address must be valid");
static_assert(
    !any_vc_uses_counter_credits || local_receiver_ack_counters_base_address != 0,
    "local_receiver_ack_counters_base_address must be valid");
static_assert(
    !any_vc_uses_counter_credits || local_receiver_completion_counters_base_address != 0,
    "local_receiver_completion_counters_base_address must be valid");

// ============================================================================
// Host signal args (named; always available, 0 when wait_for_host_signal is false)
// ============================================================================
// TODO: Add type safe getter
constexpr bool is_local_handshake_master =
    wait_for_host_signal ? (NAMED_CT_ARG("IS_LOCAL_HANDSHAKE_MASTER") != 0) : false;
constexpr uint32_t local_handshake_master_eth_chan =
    wait_for_host_signal ? NAMED_CT_ARG("LOCAL_HANDSHAKE_MASTER_ETH_CHAN") : 0;
constexpr uint32_t num_local_edms = wait_for_host_signal ? NAMED_CT_ARG("NUM_LOCAL_EDMS") : 0;
constexpr uint32_t edm_channels_mask = wait_for_host_signal ? NAMED_CT_ARG("EDM_CHANNELS_MASK") : 0;

template <size_t SLOT_SIZE_BYTES, size_t PACKET_HEADER_SIZE_BYTES>
struct BufferSlot {
    static constexpr size_t size_bytes = SLOT_SIZE_BYTES;
    static constexpr size_t header_size_bytes = PACKET_HEADER_SIZE_BYTES;
    static constexpr size_t max_payload_size_bytes = size_bytes - header_size_bytes;
};

using buffer_slot = BufferSlot<channel_buffer_size, sizeof(PACKET_HEADER_TYPE)>;

constexpr size_t NUM_FORWARDED_SENDER_CHANNELS = NUM_SENDER_CHANNELS - 1;

//////////////////////////////////////////////////////////////////////////////////////////
////                CT ARGS FETCHING DONE
//////////////////////////////////////////////////////////////////////////////////////////

constexpr size_t sender_channel_base_id = 0;
constexpr size_t receiver_channel_base_id = NUM_SENDER_CHANNELS;

// TRANSACTION IDS
// Per receiver channel, from the host, which sizes each channel's range from its final slot count: the slots per
// completion group, the number of transaction IDs and the first ID. All receiver channels of a router run on one ERISC
// and share that NoC's IDs. A channel with fewer IDs than completion groups shares them by mask.
constexpr std::array<uint8_t, MAX_NUM_RECEIVER_CHANNELS> RX_CH_COMPLETION_GROUP_SIZE = {
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_0_COMPLETION_GROUP_SIZE")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_1_COMPLETION_GROUP_SIZE")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_2_COMPLETION_GROUP_SIZE")),
};
constexpr std::array<uint8_t, MAX_NUM_RECEIVER_CHANNELS> RX_CH_NUM_TRIDS = {
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_0_NUM_TRIDS")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_1_NUM_TRIDS")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_2_NUM_TRIDS")),
};
constexpr std::array<uint8_t, MAX_NUM_RECEIVER_CHANNELS> RX_CH_TRID_STARTS = {
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_0_TRID_START")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_1_TRID_START")),
    static_cast<uint8_t>(NAMED_CT_ARG("RX_CH_2_TRID_START")),
};
static_assert(MAX_NUM_RECEIVER_CHANNELS == 3, "the host emits RX_CH_<c> transaction-ID args for three channels");
// Every channel the router runs: a group size of 1, 2 or 4, at least one ID, and the ranges one after another within
// the NoC's IDs.
constexpr bool receiver_trid_ranges_valid = [] {
    uint32_t next = 0;
    for (size_t c = 0; c < NUM_RECEIVER_CHANNELS; c++) {
        const uint32_t group_size = RX_CH_COMPLETION_GROUP_SIZE[c];
        if ((group_size != 1 && group_size != 2 && group_size != 4) || RX_CH_NUM_TRIDS[c] == 0 ||
            RX_CH_TRID_STARTS[c] != next) {
            return false;
        }
        next += RX_CH_NUM_TRIDS[c];
    }
    return next <= NOC_MAX_TRANSACTION_ID + 1;
}();
static_assert(
    receiver_trid_ranges_valid,
    "receiver transaction IDs: group sizes 1/2/4, at least one ID per channel, consecutive ranges, 16 at most");

constexpr std::array<uint32_t, MAX_NUM_RECEIVER_CHANNELS> to_receiver_packets_sent_streams =
    take_first_n_elements<MAX_NUM_RECEIVER_CHANNELS, MAX_NUM_RECEIVER_CHANNELS, uint32_t>(
        // Indexed by receiver CHANNEL, not by VC. VC2's receiver densifies onto channel 1 when VC1
        // has none and channel 2 when it does, so the host allocates this table by channel too --
        // an entry left unassigned here is a stream nobody increments and the receiver polls
        // forever, with the packets already delivered.
        std::array<uint32_t, MAX_NUM_RECEIVER_CHANNELS>{
            to_receiver_0_pkts_sent_id, to_receiver_1_pkts_sent_id, to_receiver_2_pkts_sent_id});

// not in symbol table - because not used
constexpr std::array<uint32_t, MAX_NUM_SENDER_CHANNELS> to_sender_packets_acked_streams =
    take_first_n_elements<MAX_NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, uint32_t>(
        std::array<uint32_t, SENDER_CHANNEL_POSITIONS>{// VC0
                                                       to_sender_0_pkts_acked_id,
                                                       to_sender_1_pkts_acked_id,
                                                       to_sender_2_pkts_acked_id,
                                                       to_sender_3_pkts_acked_id,
                                                       // VC0 fifth sender when present; otherwise the sentinel.
                                                       // VC1 never has first level acks.
                                                       to_sender_4_pkts_acked_id,
                                                       // VC0 sixth sender (inter-domain relay) when present
                                                       to_sender_5_pkts_acked_id,
                                                       tt::tt_fabric::k_unused_stream_id,
                                                       tt::tt_fabric::k_unused_stream_id,
                                                       // Z-router extra + VC2 (no first level acks)
                                                       tt::tt_fabric::k_unused_stream_id,
                                                       tt::tt_fabric::k_unused_stream_id,
                                                       tt::tt_fabric::k_unused_stream_id,
                                                       tt::tt_fabric::k_unused_stream_id,
                                                       tt::tt_fabric::k_unused_stream_id,
                                                       tt::tt_fabric::k_unused_stream_id});

// data section
constexpr std::array<uint32_t, MAX_NUM_SENDER_CHANNELS> to_sender_packets_completed_streams =
    take_first_n_elements<MAX_NUM_SENDER_CHANNELS, SENDER_CHANNEL_POSITIONS, uint32_t>(
        std::array<uint32_t, SENDER_CHANNEL_POSITIONS>{
            to_sender_0_pkts_completed_id,
            to_sender_1_pkts_completed_id,
            to_sender_2_pkts_completed_id,
            to_sender_3_pkts_completed_id,
            to_sender_4_pkts_completed_id,
            to_sender_5_pkts_completed_id,
            to_sender_6_pkts_completed_id,
            to_sender_7_pkts_completed_id,
            to_sender_8_pkts_completed_id,
            // Position 9 is VC2's sender: worker-type, so no router completion. The exemption follows
            // the channel type, not the position -- flat 8 is a router-type VC1 sender, named above.
            // Positions 10..13 are a forwarding VC2's senders, on counters.
            tt::tt_fabric::k_unused_stream_id,
            tt::tt_fabric::k_unused_stream_id,
            tt::tt_fabric::k_unused_stream_id,
            tt::tt_fabric::k_unused_stream_id,
            tt::tt_fabric::k_unused_stream_id});

// Miscellaneous configuration

// TODO: move this to compile time args if we need to enable it
constexpr bool enable_trid_flush_check_on_noc_txn = false;

constexpr bool is_persistent_fabric = true;

namespace tt::tt_fabric {
static_assert(
    receiver_channel_local_write_noc_ids[0] == edm_to_local_chip_noc,
    "edm_to_local_chip_noc must equal to receiver_channel_local_write_noc_ids");
static constexpr uint8_t edm_to_downstream_noc = receiver_channel_forwarding_noc_ids[0];
#ifdef ARCH_BLACKHOLE
static constexpr uint8_t worker_handshake_noc = noc_index;
#else
static constexpr uint8_t worker_handshake_noc = sender_channel_ack_noc_ids[0];
#endif
constexpr bool local_chip_noc_equals_downstream_noc =
    receiver_channel_forwarding_noc_ids[0] == receiver_channel_local_write_noc_ids[0];
static constexpr uint8_t local_chip_data_cmd_buf = receiver_channel_local_write_cmd_buf_ids[0];
// The router's pair of NoC VCs, chosen by the host: forwards to the next router go out on one, writes to this chip on
// the other, so that a packet's local writes do not queue behind its forward.
static constexpr uint8_t forward_noc_vc = NAMED_CT_ARG("EDM_NOC_VC_FORWARD");
static constexpr uint8_t local_write_noc_vc = NAMED_CT_ARG("EDM_NOC_VC_LOCAL_WRITE");
static_assert(forward_noc_vc != local_write_noc_vc, "Forward and local-write NoC VCs must differ");

// Helpers to extract num_slots from a channel's allocation entry
template <typename Allocs, auto& ChannelToEntryIndex, size_t ChannelIdx>
constexpr size_t get_channel_num_slots() {
    constexpr size_t entry_idx = ChannelToEntryIndex[ChannelIdx];
    return Allocs::template Entry<entry_idx>::num_slots;
}

// Build arrays by inspecting each channel's allocation entry
template <typename Allocs, auto& ChannelToEntryIndex, size_t NumChannels, size_t... Indices>
constexpr std::array<size_t, NumChannels> build_num_slots_array_impl(std::index_sequence<Indices...>) {
    return {get_channel_num_slots<Allocs, ChannelToEntryIndex, Indices>()...};
}

template <typename Allocs, auto& ChannelToEntryIndex, size_t NumChannels>
constexpr std::array<size_t, NumChannels> build_num_slots_array() {
    return build_num_slots_array_impl<Allocs, ChannelToEntryIndex, NumChannels>(
        std::make_index_sequence<NumChannels>{});
}

constexpr std::array<size_t, NUM_SENDER_CHANNELS> SENDER_NUM_BUFFERS_ARRAY =
    build_num_slots_array<channel_allocs, SENDER_TO_ENTRY_IDX, NUM_SENDER_CHANNELS>();

constexpr std::array<size_t, NUM_RECEIVER_CHANNELS> RECEIVER_NUM_BUFFERS_ARRAY =
    build_num_slots_array<channel_allocs, RECEIVER_TO_ENTRY_IDX, NUM_RECEIVER_CHANNELS>();

constexpr std::array<size_t, NUM_RECEIVER_CHANNELS> REMOTE_RECEIVER_NUM_BUFFERS_ARRAY = build_num_slots_array<
    eth_remote_channel_allocs,
    eth_remote_channel_allocs::receiver_channel_to_entry_index,
    NUM_RECEIVER_CHANNELS>();

}  // namespace tt::tt_fabric

//-------------------------------- Channel Trimming --------------------------------//
// channel trimming is a feature that allows the router to trim channels that are not used.
// this is useful for reducing the amount of compute needed by the router.

// Whether the VC's receiver channel forwards nothing: it only delivers to this chip (VC0's on a speedy-path router,
// VC2's in neighbour exchange), or a channel-trimming capture saw nothing on the VC. The host computes
// DISABLE_RX_CH<n>_FORWARDING per VC (n is the VC), so the array is indexed by VC, not by receiver channel: VC2's
// receiver channel is channel 1 on routers without VC1 (vc_of_receiver_channel).
constexpr bool disable_rx_ch0_forwarding = get_named_compile_time_arg_val("DISABLE_RX_CH0_FORWARDING") != 0;
constexpr bool disable_rx_ch1_forwarding = get_named_compile_time_arg_val("DISABLE_RX_CH1_FORWARDING") != 0;
constexpr bool disable_rx_ch2_forwarding = get_named_compile_time_arg_val("DISABLE_RX_CH2_FORWARDING") != 0;
constexpr std::array<bool, MAX_NUM_VCS> is_vc_forwarding_disabled = {
    disable_rx_ch0_forwarding, disable_rx_ch1_forwarding, disable_rx_ch2_forwarding};

constexpr bool ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE =
    get_named_compile_time_arg_val("ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE");
constexpr size_t RESOURCE_USAGE_CAPTURE_OUTPUT_L1_ADDRESS =
    ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE
        ? get_named_compile_time_arg_val("RESOURCE_USAGE_CAPTURE_OUTPUT_L1_ADDRESS")
        : 0;
constexpr uint32_t PACKED_DOWNSTREAM_VC0_SENDER_CHANNEL_IDS =
    ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE && is_2d_fabric
        ? get_named_compile_time_arg_val("PACKED_DOWNSTREAM_VC0_SENDER_CHANNEL_IDS")
        : 0;
constexpr uint32_t PACKED_DOWNSTREAM_VC1_SENDER_CHANNEL_IDS =
    ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE && is_2d_fabric
        ? get_named_compile_time_arg_val("PACKED_DOWNSTREAM_VC1_SENDER_CHANNEL_IDS")
        : 0;

using ChannelTrimmingUsagePtr = tt::tt_fabric::FabricDatapathUsageL1Ptr<
    ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE,
    RESOURCE_USAGE_CAPTURE_OUTPUT_L1_ADDRESS,
    MAX_NUM_VCS,
    MAX_NUM_SENDER_CHANNELS>;
constexpr ChannelTrimmingUsagePtr channel_trimming_usage_recorder{};

//-------------------------------- Credit Amortization --------------------------------//
constexpr uint32_t SENDER_CREDIT_AMORTIZATION_FREQUENCY =
    get_named_compile_time_arg_val("SENDER_CREDIT_AMORTIZATION_FREQUENCY");
constexpr uint32_t RECEIVER_CREDIT_AMORTIZATION_FREQUENCY =
    get_named_compile_time_arg_val("RECEIVER_CREDIT_AMORTIZATION_FREQUENCY");
constexpr bool super_speedy_mode = enable_speedy_vc0;
static_assert(
    !super_speedy_mode || SENDER_CREDIT_AMORTIZATION_FREQUENCY > 0,
    "super_speedy_mode requires sender credit amortization to be enabled");
static_assert(
    !super_speedy_mode || RECEIVER_CREDIT_AMORTIZATION_FREQUENCY > 0,
    "super_speedy_mode requires receiver credit amortization to be enabled");

//-------------------------------- Inter-domain --------------------------------//
constexpr bool is_inter_domain_router =
    has_named_ct_arg("INTER_DOMAIN_ROUTER") && NAMED_CT_ARG("INTER_DOMAIN_ROUTER") != 0;
constexpr uint32_t inter_domain_ctrl_addr = is_inter_domain_router ? NAMED_CT_ARG("INTER_DOMAIN_CTRL_ADDR") : 0;
static_assert(!is_inter_domain_router || NUM_ACTIVE_ERISCS == 2, "inter-domain routers run on two ERISCs");
// An inter-domain router whose link is down relays all it sends into the relay sender channel (VC0, at fabric position
// INTER_DOMAIN_RELAY_SENDER_POSITION) of a same-side router on another plane (router_inter_domain_relay.hpp).
constexpr bool is_inter_domain_relay = NAMED_CT_ARG_OR("INTER_DOMAIN_RELAY", 0) != 0;
// A live inter-domain router owning a plane, with a same-side aux router (a live link, no plane in this domain): it
// splits what it would send over its link by destination chip (the low bit set: to the aux router's relay sender),
// through the same relay connection (scenario 3).
constexpr bool is_inter_domain_split = NAMED_CT_ARG_OR("INTER_DOMAIN_SPLIT", 0) != 0;
// Either one has the inter-domain relay block in its runtime args (the router's shape says so)
constexpr bool has_inter_domain_relay_target = router_shape.inter_domain_relay;
static_assert(has_inter_domain_relay_target == (is_inter_domain_relay || is_inter_domain_split));
constexpr uint32_t inter_domain_relay_num_slots = NAMED_CT_ARG_OR("INTER_DOMAIN_RELAY_NUM_SLOTS", 0);
constexpr uint32_t inter_domain_relay_sender_position = NAMED_CT_ARG_OR("INTER_DOMAIN_RELAY_SENDER_POSITION", 0);
// its copy of the target's free slots, which the target credits: VC0's first downstream register, which a perimeter
// router never forwards on (it has no VC0 receiver; the host checks)
constexpr uint32_t inter_domain_relay_credit_stream = vc_0_free_slots_from_downstream_edge_1_stream_id;
static_assert(!is_inter_domain_relay || is_inter_domain_router, "only an inter-domain router relays");
static_assert(!(is_inter_domain_relay && is_inter_domain_split));
// An inter-domain router whose side has a relaying router (a down link) scatters what it receives across two planes:
// its own and the relaying router's (the partner plane), by the destination chip's low bit, so each destination keeps
// one plane and its packets their order. The partner plane's downstream connections are listed as VC0's (a perimeter
// router has no VC0 receiver) and kept in VC0's local credit registers.
constexpr bool is_inter_domain_scatter = NAMED_CT_ARG_OR("INTER_DOMAIN_SCATTER", 0) != 0;
static_assert(!is_inter_domain_scatter || (is_inter_domain_router && !is_inter_domain_relay));
#if !defined(FABRIC_2D)
static_assert(!is_inter_domain_scatter, "scatter is 2D only (1D sparse multicast takes no scatter decision)");
#endif
// Scenario 4 (receive side, fewer planes than live links). An aux router (a live link on a plane its chip has no domain
// router on) hands everything its VC2 receiver takes to the receive relay of a same-side router owning a plane: that
// router's VC0 receiver channel (channel 0), idle on an inter-domain router (its peer sends only into VC2). The owner
// lands and forwards those packets on its plane like its own VC2 arrivals (receiver key kReceiveRelayKey).
constexpr bool is_inter_domain_rx_relay = NAMED_CT_ARG_OR("INTER_DOMAIN_RX_RELAY", 0) != 0;      // the aux router
constexpr bool is_inter_domain_rx_relayed = NAMED_CT_ARG_OR("INTER_DOMAIN_RX_RELAYED", 0) != 0;  // the owner
// either one has the receive relay block in its runtime args (the router's shape says so)
static_assert(router_shape.inter_domain_receive_relay == (is_inter_domain_rx_relay || is_inter_domain_rx_relayed));
constexpr uint32_t inter_domain_rx_relay_num_slots = NAMED_CT_ARG_OR("INTER_DOMAIN_RX_RELAY_NUM_SLOTS", 0);
// The aux's copy of the owner's free receive-relay slots, which the owner credits: VC0's second downstream register (a
// perimeter router never forwards on VC0, and an aux router neither relays nor scatters)
constexpr uint32_t inter_domain_rx_relay_credit_stream = vc_0_free_slots_from_downstream_edge_2_stream_id;
static_assert(!(is_inter_domain_rx_relay || is_inter_domain_rx_relayed) || is_inter_domain_router);
static_assert(!(is_inter_domain_rx_relay && is_inter_domain_rx_relayed), "an aux router owns no plane");
static_assert(!(is_inter_domain_rx_relay && (is_inter_domain_relay || is_inter_domain_scatter)));
static_assert(!(is_inter_domain_rx_relayed && (is_inter_domain_relay || is_inter_domain_scatter)));
static_assert(!is_inter_domain_rx_relay || inter_domain_rx_relay_num_slots > 0);
