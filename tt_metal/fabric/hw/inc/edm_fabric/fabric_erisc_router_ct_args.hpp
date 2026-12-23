// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/fabric_common.h"
#include "hostdevcommon/fabric_router_shape.h"

#include "tt_metal/fabric/hw/inc/named_compile_time_args.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_trimming.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_channel_progress_log_types.hpp"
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

// ============================================================================
// Stream IDs (from named compile-time arguments; the per-channel and per-downstream tables are below)
// ============================================================================
constexpr uint32_t vc2_receiver_free_slots_stream_id = NAMED_CT_ARG("VC2_RECEIVER_FREE_SLOTS_STREAM_ID");
constexpr uint32_t tensix_relay_local_free_slots_stream_id = NAMED_CT_ARG("TENSIX_RELAY_LOCAL_FREE_SLOTS_STREAM_ID");
constexpr uint32_t MULTI_RISC_TEARDOWN_SYNC_STREAM_ID = NAMED_CT_ARG("MULTI_RISC_TEARDOWN_SYNC_STREAM_ID");
constexpr uint32_t ETH_RETRAIN_LINK_SYNC_STREAM_ID = NAMED_CT_ARG("ETH_RETRAIN_LINK_SYNC_STREAM_ID");

// ============================================================================
// Maximum channel counts
// ============================================================================
constexpr size_t MAX_NUM_SENDER_CHANNELS = router_shape.max_sender_channels;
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
// The sender channels this router has: the compact indices [0, OWN_SENDER_CHANNELS) are valid, and
// fabric_position_for_compact_sender is only meaningful for them.
constexpr size_t OWN_SENDER_CHANNELS =
    ACTUAL_VC0_SENDER_CHANNELS + ACTUAL_VC1_SENDER_CHANNELS + ACTUAL_VC2_SENDER_CHANNELS;

// The stream-credit tables (to_sender_packets_acked_streams, _completed_streams) are fabric-flat: the host lays them
// out by the fabric's maximum sender counts. This router's own arrays stay compact (VC*_LOCAL_CHANNEL_START); the two
// index spaces convert through fabric_position_for_compact_sender.
constexpr size_t VC1_FABRIC_POSITION_START = NAMED_CT_ARG("VC1_FABRIC_POSITION_START");
constexpr size_t VC2_FABRIC_POSITION_START = NAMED_CT_ARG("VC2_FABRIC_POSITION_START");

// A channel's fabric position in those tables, from this router's compact channel index.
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

// A VC with no receiver channel on this router (receiver_channel_by_vc)
constexpr size_t kNoReceiverChannel = 0xff;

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
// Each VC's receiver channel: its index in the host's per-receiver-channel arrays (RX_CH_<r>_*, the allocation
// entries, TO_RECEIVER_<r>_PKTS_SENT_ID), the host's numbering of the router's receivers in VC order;
// kNoReceiverChannel where the router has no receiver on the VC (RECEIVER_CHANNEL_OF_VC<v>). The host decides it: a VC
// whose receiver holds no storage has none (an inter-domain router's VC0 where each router sizes its own channels).
constexpr std::array<size_t, MAX_NUM_VCS> receiver_channel_by_vc = {
    NAMED_CT_ARG("RECEIVER_CHANNEL_OF_VC0"),
    NAMED_CT_ARG("RECEIVER_CHANNEL_OF_VC1"),
    NAMED_CT_ARG("RECEIVER_CHANNEL_OF_VC2")};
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

// ============================================================================
// Free-slots stream registers
// ============================================================================
// Each of this router's sender channels' own free-slots register, by compact index
// (SENDER_CH_<c>_FREE_SLOTS_STREAM_ID): the host names it, so nothing here maps a position to a register.
constexpr std::array<uint32_t, MAX_NUM_SENDER_CHANNELS> own_sender_free_slots_streams =
    tt::tt_fabric::named_ct_arg_array<uint32_t, MAX_NUM_SENDER_CHANNELS>("SENDER_CH_", "_FREE_SLOTS_STREAM_ID");

// The packets-received register of the remote receiver each VC's senders write into, on the link peer
// (VC<v>_REMOTE_RECEIVER_PKTS_SENT_ID): the peer's own register, named by the host.
constexpr std::array<uint32_t, MAX_NUM_VCS> remote_receiver_packets_received_streams = {
    NAMED_CT_ARG("VC0_REMOTE_RECEIVER_PKTS_SENT_ID"),
    NAMED_CT_ARG("VC1_REMOTE_RECEIVER_PKTS_SENT_ID"),
    NAMED_CT_ARG("VC2_REMOTE_RECEIVER_PKTS_SENT_ID")};

// Downstream entries per VC in the host's tables: one per direction a downstream router can be in.
constexpr size_t NUM_DOWNSTREAM_ENTRIES_PER_VC = tt::tt_fabric::num_downstream_free_slots_names_per_vc;

// Every downstream entry of a VC when `present`, else none.
constexpr std::array<bool, NUM_DOWNSTREAM_ENTRIES_PER_VC> all_downstream_entries(bool present) {
    std::array<bool, NUM_DOWNSTREAM_ENTRIES_PER_VC> entries{};
    for (size_t entry = 0; entry < NUM_DOWNSTREAM_ENTRIES_PER_VC; entry++) {
        entries[entry] = present;
    }
    return entries;
}

// This router's local copy of each downstream router's free slots, by VC that forwards to routers and by downstream
// entry (the host's compact order, named from 1: VC<n>_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_<entry + 1>_STREAM_ID). The host
// emits VC2's only when VC2 forwards; k_unused_stream_id otherwise.
constexpr std::array<std::array<uint32_t, NUM_DOWNSTREAM_ENTRIES_PER_VC>, MAX_NUM_VCS> local_downstream_credit_streams =
    {{
        tt::tt_fabric::named_ct_arg_array_if<uint32_t, NUM_DOWNSTREAM_ENTRIES_PER_VC>(
            "VC0_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_",
            "_STREAM_ID",
            all_downstream_entries(true),
            tt::tt_fabric::k_unused_stream_id,
            /*index_offset=*/1),
        tt::tt_fabric::named_ct_arg_array_if<uint32_t, NUM_DOWNSTREAM_ENTRIES_PER_VC>(
            "VC1_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_",
            "_STREAM_ID",
            all_downstream_entries(true),
            tt::tt_fabric::k_unused_stream_id,
            /*index_offset=*/1),
        tt::tt_fabric::named_ct_arg_array_if<uint32_t, NUM_DOWNSTREAM_ENTRIES_PER_VC>(
            "VC2_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_",
            "_STREAM_ID",
            all_downstream_entries(vc2_forwards),
            tt::tt_fabric::k_unused_stream_id,
            /*index_offset=*/1),
    }};
// Each downstream entry's free-slots register on the downstream router (the sender channel there that takes this
// router's traffic), by the VC whose local credit registers keep this router's copies, as those
// (VC<n>_DOWNSTREAM_EDGE_<entry + 1>_REMOTE_FREE_SLOTS_STREAM_ID): the host names the downstream's own register.
constexpr std::array<std::array<uint32_t, NUM_DOWNSTREAM_ENTRIES_PER_VC>, MAX_NUM_VCS>
    remote_downstream_free_slots_streams = {{
        tt::tt_fabric::named_ct_arg_array_if<uint32_t, NUM_DOWNSTREAM_ENTRIES_PER_VC>(
            "VC0_DOWNSTREAM_EDGE_",
            "_REMOTE_FREE_SLOTS_STREAM_ID",
            all_downstream_entries(true),
            tt::tt_fabric::k_unused_stream_id,
            /*index_offset=*/1),
        tt::tt_fabric::named_ct_arg_array_if<uint32_t, NUM_DOWNSTREAM_ENTRIES_PER_VC>(
            "VC1_DOWNSTREAM_EDGE_",
            "_REMOTE_FREE_SLOTS_STREAM_ID",
            all_downstream_entries(true),
            tt::tt_fabric::k_unused_stream_id,
            /*index_offset=*/1),
        tt::tt_fabric::named_ct_arg_array_if<uint32_t, NUM_DOWNSTREAM_ENTRIES_PER_VC>(
            "VC2_DOWNSTREAM_EDGE_",
            "_REMOTE_FREE_SLOTS_STREAM_ID",
            all_downstream_entries(vc2_forwards),
            tt::tt_fabric::k_unused_stream_id,
            /*index_offset=*/1),
    }};
// Remote channel info (always available; 0 when inactive)
constexpr size_t remote_worker_sender_channel = NAMED_CT_ARG("REMOTE_WORKER_SENDER_CHANNEL");

// UDM mode (always available; 0 when inactive)
constexpr bool udm_mode = router_shape.udm_mode;
constexpr uint32_t LOCAL_RELAY_NUM_BUFFERS = NAMED_CT_ARG("LOCAL_RELAY_NUM_BUFFERS");

// ============================================================================
// Channel allocations
// ============================================================================
using channel_allocs = ChannelAllocations<LocalChannelAllocationNames, NUM_SENDER_CHANNELS, NUM_RECEIVER_CHANNELS>;

constexpr std::array<size_t, NUM_SENDER_CHANNELS> SENDER_TO_ENTRY_IDX = channel_allocs::sender_channel_to_entry_index;
constexpr std::array<size_t, NUM_RECEIVER_CHANNELS> RECEIVER_TO_ENTRY_IDX =
    channel_allocs::receiver_channel_to_entry_index;

// The link peer's receiver each sender VC writes into, by the sender's VC (REMOTE_RECEIVER_VC_<v>_ALLOC_ENTRY): its
// entry in the remote block, or kNoRemoteReceiver where the host resolved none (a VC without senders). The host
// resolves it from the peer's own layout, so the peer's receivers need not match this router's in count or position.
using eth_remote_channel_allocs = ChannelAllocations<RemoteChannelAllocationNames, 0, MAX_NUM_VCS>;
constexpr size_t kNoRemoteReceiver = 0xff;
constexpr std::array<size_t, MAX_NUM_VCS> REMOTE_RECEIVER_ENTRY_OF_VC =
    eth_remote_channel_allocs::receiver_channel_to_entry_index;

// ============================================================================
// Sender channel connection info addresses (named args)
// ============================================================================
// Each sender channel's connection info (its worker's location, the read counter a disconnected worker's credits go
// to), in L1 at compile-time addresses (LOCAL_SENDER_CH_<c>_CONN_INFO_ADDR).
constexpr std::array<size_t, MAX_NUM_SENDER_CHANNELS> sender_connection_info_addrs =
    tt::tt_fabric::named_ct_arg_array<size_t, MAX_NUM_SENDER_CHANNELS>("LOCAL_SENDER_CH_", "_CONN_INFO_ADDR");
// Each worker channel's connection semaphore (0 for any other channel), at a compile-time address: the router reads it
// every pass (SENDER_CH_<c>_WORKER_CONNECTION_SEMAPHORE_ADDR).
constexpr std::array<size_t, MAX_NUM_SENDER_CHANNELS> worker_connection_semaphore_addrs =
    tt::tt_fabric::named_ct_arg_array<size_t, MAX_NUM_SENDER_CHANNELS>(
        "SENDER_CH_", "_WORKER_CONNECTION_SEMAPHORE_ADDR");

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
constexpr std::array<bool, MAX_NUM_SENDER_CHANNELS> is_sender_channel_worker =
    tt::tt_fabric::named_ct_arg_array<bool, MAX_NUM_SENDER_CHANNELS>("SENDER_CH_", "_IS_WORKER_CHANNEL");
// Whether this ERISC services the channel (IS_SENDER_CHANNEL_<c>_SERVICED, IS_RECEIVER_CHANNEL_<c>_SERVICED).
constexpr std::array<bool, MAX_NUM_SENDER_CHANNELS> is_sender_channel_serviced =
    tt::tt_fabric::named_ct_arg_array<bool, MAX_NUM_SENDER_CHANNELS>("IS_SENDER_CHANNEL_", "_SERVICED");
constexpr std::array<bool, MAX_NUM_RECEIVER_CHANNELS> is_receiver_channel_serviced =
    tt::tt_fabric::named_ct_arg_array<bool, MAX_NUM_RECEIVER_CHANNELS>("IS_RECEIVER_CHANNEL_", "_SERVICED");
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
    for (size_t vc = 0; vc < MAX_NUM_VCS; vc++) {
        if (receiver_channel_by_vc[vc] == receiver_channel) {
            return vc;
        }
    }
    return MAX_NUM_VCS;
}

// The map is one-to-one onto the router's receiver channels: each channel is one VC's, each VC has at most one.
constexpr bool receiver_map_is_valid() {
    for (size_t rx = 0; rx < NUM_RECEIVER_CHANNELS; rx++) {
        size_t owners = 0;
        for (size_t vc = 0; vc < MAX_NUM_VCS; vc++) {
            owners += receiver_channel_by_vc[vc] == rx;
        }
        if (owners != 1) {
            return false;
        }
    }
    for (size_t vc = 0; vc < MAX_NUM_VCS; vc++) {
        if (receiver_channel_by_vc[vc] != kNoReceiverChannel && receiver_channel_by_vc[vc] >= NUM_RECEIVER_CHANNELS) {
            return false;
        }
    }
    return true;
}
static_assert(
    receiver_map_is_valid(), "RECEIVER_CHANNEL_OF_VC<v> must number the router's receiver channels once each");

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
    ACTUAL_VC0_SENDER_CHANNELS == 0 || receiver_channel_by_vc[0] == kNoReceiverChannel ||
        sender_channel_uses_counter_credits(0) == receiver_channel_uses_counter_credits(receiver_channel_by_vc[0]),
    "VC0 sender and receiver disagree on credit transport");
static_assert(
    ACTUAL_VC1_SENDER_CHANNELS == 0 || receiver_channel_by_vc[1] == kNoReceiverChannel ||
        sender_channel_uses_counter_credits(VC1_LOCAL_CHANNEL_START) ==
            receiver_channel_uses_counter_credits(receiver_channel_by_vc[1]),
    "VC1 sender and receiver disagree on credit transport");
static_assert(
    ACTUAL_VC2_SENDER_CHANNELS == 0 || receiver_channel_by_vc[2] == kNoReceiverChannel ||
        sender_channel_uses_counter_credits(VC2_LOCAL_CHANNEL_START) ==
            receiver_channel_uses_counter_credits(receiver_channel_by_vc[2]),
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
constexpr std::array<bool, MAX_NUM_RECEIVER_CHANNELS> receiver_channel_is_intermesh_ingress =
    tt::tt_fabric::named_ct_arg_array<bool, MAX_NUM_RECEIVER_CHANNELS>("IS_RECEIVER_CHANNEL_", "_INTERMESH_INGRESS");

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
constexpr std::array<bool, MAX_NUM_RECEIVER_CHANNELS> receiver_channel_is_intermesh_ingress{};
constexpr bool vc2_domain = false;
#endif

// ============================================================================
// Sender channel per-channel arrays (SENDER_CH_<c>_<feature>, one per sender channel)
// ============================================================================
constexpr std::array<bool, NUM_SENDER_CHANNELS> sender_ch_live_check_skip =
    tt::tt_fabric::named_ct_arg_array<bool, NUM_SENDER_CHANNELS>("SENDER_CH_", "_LIVE_CHECK_SKIP");
constexpr std::array<bool, NUM_SENDER_CHANNELS> sender_ch_wait_static_connection =
    tt::tt_fabric::named_ct_arg_array<bool, NUM_SENDER_CHANNELS>("SENDER_CH_", "_WAIT_STATIC_CONNECTION");

// A channel is a "traffic injection channel" if it is a sender channel that is adding *new*
// traffic to this dimension/ring. Examples include channels service worker traffic and
// sender channels that receive traffic from a "turn" (e.g. an EAST channel receiving traffic from NORTH)
// This attribute is necessary to support bubble flow control.
constexpr std::array<bool, NUM_SENDER_CHANNELS> sender_channel_is_traffic_injection_channel =
    tt::tt_fabric::named_ct_arg_array<bool, NUM_SENDER_CHANNELS>("SENDER_CH_", "_IS_INJECTION");
// Bubble flow control, per VC (VC0, VC1): free far-receiver slots an injection channel needs before it sends.
constexpr std::array<size_t, 2> BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS = {
    enable_deadlock_avoidance ? NAMED_CT_ARG("BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS_VC0") : 0,
    enable_deadlock_avoidance ? NAMED_CT_ARG("BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS_VC1") : 0};

constexpr std::array<size_t, NUM_SENDER_CHANNELS> sender_channel_ack_noc_ids =
    tt::tt_fabric::named_ct_arg_array<size_t, NUM_SENDER_CHANNELS>("SENDER_CH_", "_ACK_NOC_ID");
constexpr std::array<uint8_t, NUM_SENDER_CHANNELS> sender_channel_ack_cmd_buf_ids =
    tt::tt_fabric::named_ct_arg_array<uint8_t, NUM_SENDER_CHANNELS>("SENDER_CH_", "_ACK_CMD_BUF_ID");

// ============================================================================
// Receiver channel per-channel arrays
// ============================================================================
constexpr std::array<size_t, NUM_RECEIVER_CHANNELS> receiver_channel_forwarding_noc_ids =
    tt::tt_fabric::named_ct_arg_array<size_t, NUM_RECEIVER_CHANNELS>("RX_CH_", "_FWD_NOC_ID");
constexpr std::array<uint8_t, NUM_RECEIVER_CHANNELS> receiver_channel_forwarding_data_cmd_buf_ids =
    tt::tt_fabric::named_ct_arg_array<uint8_t, NUM_RECEIVER_CHANNELS>("RX_CH_", "_FWD_DATA_CMD_BUF_ID");
constexpr std::array<uint8_t, NUM_RECEIVER_CHANNELS> receiver_channel_forwarding_sync_cmd_buf_ids =
    tt::tt_fabric::named_ct_arg_array<uint8_t, NUM_RECEIVER_CHANNELS>("RX_CH_", "_FWD_SYNC_CMD_BUF_ID");
constexpr std::array<size_t, NUM_RECEIVER_CHANNELS> receiver_channel_local_write_noc_ids =
    tt::tt_fabric::named_ct_arg_array<size_t, NUM_RECEIVER_CHANNELS>("RX_CH_", "_LOCAL_WRITE_NOC_ID");
constexpr std::array<uint8_t, NUM_RECEIVER_CHANNELS> receiver_channel_local_write_cmd_buf_ids =
    tt::tt_fabric::named_ct_arg_array<uint8_t, NUM_RECEIVER_CHANNELS>("RX_CH_", "_LOCAL_WRITE_CMD_BUF_ID");

// ============================================================================
// Telemetry
// ============================================================================
constexpr bool ENABLE_FABRIC_TELEMETRY = static_cast<bool>(NAMED_CT_ARG("ENABLE_FABRIC_TELEMETRY"));

constexpr uint8_t FABRIC_TELEMETRY_STATS_MASK = static_cast<uint8_t>(NAMED_CT_ARG("FABRIC_TELEMETRY_STATS_MASK"));
constexpr bool FABRIC_TELEMETRY_ROUTER_STATE = tt::tt_fabric::is_telemetry_statistic_written(
    ENABLE_FABRIC_TELEMETRY, FABRIC_TELEMETRY_STATS_MASK, DynamicStatistics::ROUTER_STATE);
constexpr bool FABRIC_TELEMETRY_BANDWIDTH = tt::tt_fabric::is_telemetry_statistic_written(
    ENABLE_FABRIC_TELEMETRY, FABRIC_TELEMETRY_STATS_MASK, DynamicStatistics::BANDWIDTH);
constexpr bool FABRIC_TELEMETRY_HEARTBEAT_TX = tt::tt_fabric::is_telemetry_statistic_written(
    ENABLE_FABRIC_TELEMETRY, FABRIC_TELEMETRY_STATS_MASK, DynamicStatistics::HEARTBEAT_TX);
constexpr bool FABRIC_TELEMETRY_HEARTBEAT_RX = tt::tt_fabric::is_telemetry_statistic_written(
    ENABLE_FABRIC_TELEMETRY, FABRIC_TELEMETRY_STATS_MASK, DynamicStatistics::HEARTBEAT_RX);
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
constexpr std::array<uint8_t, MAX_NUM_RECEIVER_CHANNELS> RX_CH_COMPLETION_GROUP_SIZE =
    tt::tt_fabric::named_ct_arg_array<uint8_t, MAX_NUM_RECEIVER_CHANNELS>("RX_CH_", "_COMPLETION_GROUP_SIZE");
constexpr std::array<uint8_t, MAX_NUM_RECEIVER_CHANNELS> RX_CH_NUM_TRIDS =
    tt::tt_fabric::named_ct_arg_array<uint8_t, MAX_NUM_RECEIVER_CHANNELS>("RX_CH_", "_NUM_TRIDS");
constexpr std::array<uint8_t, MAX_NUM_RECEIVER_CHANNELS> RX_CH_TRID_STARTS =
    tt::tt_fabric::named_ct_arg_array<uint8_t, MAX_NUM_RECEIVER_CHANNELS>("RX_CH_", "_TRID_START");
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

// Each receiver channel's packets-received register (TO_RECEIVER_<c>_PKTS_SENT_ID). Indexed by receiver CHANNEL, not by
// VC: VC2's receiver densifies onto channel 1 when VC1 has none and channel 2 when it does, so the host allocates this
// table by channel too -- an entry left unassigned here is a stream nobody increments and the receiver polls forever,
// with the packets already delivered.
constexpr std::array<uint32_t, MAX_NUM_RECEIVER_CHANNELS> to_receiver_packets_sent_streams =
    tt::tt_fabric::named_ct_arg_array<uint32_t, MAX_NUM_RECEIVER_CHANNELS>("TO_RECEIVER_", "_PKTS_SENT_ID");

// The stream-register credit path's first-level-ack and completion registers, by the link peer's sender position (a
// receiver credits the peer sender named by the packet's src_id). They are indexed by the peer's positions, not this
// router's, so the host emits fixed tables rather than this router's channels. Each entry holds k_unused_stream_id
// where the VC carries its credits in L1 counters.
constexpr std::array<bool, MAX_NUM_SENDER_CHANNELS> sender_positions_below(size_t count) {
    std::array<bool, MAX_NUM_SENDER_CHANNELS> present{};
    for (size_t position = 0; position < MAX_NUM_SENDER_CHANNELS; position++) {
        present[position] = position < count;
    }
    return present;
}
constexpr std::array<uint32_t, MAX_NUM_SENDER_CHANNELS> to_sender_packets_acked_streams =
    tt::tt_fabric::named_ct_arg_array_if<uint32_t, MAX_NUM_SENDER_CHANNELS>(
        "TO_SENDER_",
        "_PKTS_ACKED_ID",
        sender_positions_below(tt::tt_fabric::num_pkts_acked_names),
        tt::tt_fabric::k_unused_stream_id);
constexpr std::array<uint32_t, MAX_NUM_SENDER_CHANNELS> to_sender_packets_completed_streams =
    tt::tt_fabric::named_ct_arg_array_if<uint32_t, MAX_NUM_SENDER_CHANNELS>(
        "TO_SENDER_",
        "_PKTS_COMPLETED_ID",
        sender_positions_below(tt::tt_fabric::num_pkts_completed_names),
        tt::tt_fabric::k_unused_stream_id);

// Miscellaneous configuration

// TODO: move this to compile time args if we need to enable it
constexpr bool enable_trid_flush_check_on_noc_txn = false;

constexpr bool is_persistent_fabric = true;

namespace tt::tt_fabric {
// The router's NoCs and local-write command buffer, one per router (EDM_TO_DOWNSTREAM_NOC, EDM_LOCAL_WRITE_NOC,
// EDM_LOCAL_WRITE_CMD_BUF): every receiver channel it has uses them, and a router may have none (a relaying
// inter-domain router).
static constexpr uint8_t edm_to_downstream_noc = NAMED_CT_ARG("EDM_TO_DOWNSTREAM_NOC");
constexpr uint8_t edm_local_write_noc = NAMED_CT_ARG("EDM_LOCAL_WRITE_NOC");
static_assert(edm_local_write_noc == edm_to_local_chip_noc, "edm_to_local_chip_noc must equal EDM_LOCAL_WRITE_NOC");
constexpr bool every_receiver_uses_the_routers_nocs() {
    for (size_t c = 0; c < NUM_RECEIVER_CHANNELS; c++) {
        if (receiver_channel_forwarding_noc_ids[c] != edm_to_downstream_noc ||
            receiver_channel_local_write_noc_ids[c] != edm_local_write_noc ||
            receiver_channel_local_write_cmd_buf_ids[c] != NAMED_CT_ARG("EDM_LOCAL_WRITE_CMD_BUF")) {
            return false;
        }
    }
    return true;
}
static_assert(every_receiver_uses_the_routers_nocs(), "every receiver channel uses the router's NoCs");
#ifdef ARCH_BLACKHOLE
static constexpr uint8_t worker_handshake_noc = noc_index;
#else
static constexpr uint8_t worker_handshake_noc = sender_channel_ack_noc_ids[0];
#endif
constexpr bool local_chip_noc_equals_downstream_noc = edm_to_downstream_noc == edm_local_write_noc;
static constexpr uint8_t local_chip_data_cmd_buf = NAMED_CT_ARG("EDM_LOCAL_WRITE_CMD_BUF");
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

//-------------------------------- Channel Progress Log --------------------------------//

// The channel progress log: with it on, the router copies each channel's progress into a block of its L1 every time it
// changes (TT_METAL_FABRIC_ENABLE_CHANNEL_PROGRESS_LOG). The host feeds the address only with the log on.
constexpr bool ENABLE_CHANNEL_PROGRESS_LOG = get_named_compile_time_arg_val("ENABLE_CHANNEL_PROGRESS_LOG") != 0;
constexpr size_t CHANNEL_PROGRESS_LOG_L1_ADDRESS =
    ENABLE_CHANNEL_PROGRESS_LOG ? get_named_compile_time_arg_val("CHANNEL_PROGRESS_LOG_L1_ADDRESS") : 0;
// The block's layout: one for every router on every fabric, whatever this router's maximums, which must fit it.
using RouterChannelProgressLog = tt::tt_fabric::RouterChannelProgressLog;
static_assert(
    MAX_NUM_SENDER_CHANNELS <= tt::tt_fabric::k_channel_progress_log_sender_channels &&
        MAX_NUM_RECEIVER_CHANNELS <= tt::tt_fabric::k_channel_progress_log_receiver_channels &&
        MAX_NUM_VCS <= tt::tt_fabric::k_channel_progress_log_vcs,
    "the channel progress log has a record for each of the router's channels and VCs");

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
// An inter-domain router whose link is down relays all it sends into the relay sender channel (VC0) of a same-side
// router on another plane (router_inter_domain_relay.hpp).
constexpr bool is_inter_domain_relay = NAMED_CT_ARG_OR("INTER_DOMAIN_RELAY", 0) != 0;
// A live inter-domain router owning a plane, with a same-side aux router (a live link, no plane in this domain): it
// splits what it would send over its link by destination chip (the low bit set: to the aux router's relay sender),
// through the same relay connection (scenario 3).
constexpr bool is_inter_domain_split = NAMED_CT_ARG_OR("INTER_DOMAIN_SPLIT", 0) != 0;
// Either one has the inter-domain relay block in its runtime args (the router's shape says so)
constexpr bool has_inter_domain_relay_target = router_shape.inter_domain_relay;
static_assert(has_inter_domain_relay_target == (is_inter_domain_relay || is_inter_domain_split));
constexpr uint32_t inter_domain_relay_num_slots = NAMED_CT_ARG_OR("INTER_DOMAIN_RELAY_NUM_SLOTS", 0);
// The relay target's free-slots register on its router (INTER_DOMAIN_RELAY_REMOTE_FREE_SLOTS_STREAM_ID)
constexpr uint32_t inter_domain_relay_remote_free_slots_stream =
    NAMED_CT_ARG("INTER_DOMAIN_RELAY_REMOTE_FREE_SLOTS_STREAM_ID");
// its copy of the target's free slots, which the target credits: VC0's first downstream register, which a perimeter
// router never forwards on (it has no VC0 receiver; the host checks)
constexpr uint32_t inter_domain_relay_credit_stream = local_downstream_credit_streams[0][0];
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
constexpr uint32_t inter_domain_rx_relay_credit_stream = local_downstream_credit_streams[0][1];
// The owner's receive relay queue's packets-received register, which an aux router bumps
// (INTER_DOMAIN_RX_RELAY_REMOTE_STREAM_ID)
constexpr uint32_t inter_domain_rx_relay_remote_stream = NAMED_CT_ARG("INTER_DOMAIN_RX_RELAY_REMOTE_STREAM_ID");
// The owner's receive relay queue is its VC0 receiver channel
constexpr size_t inter_domain_rx_queue_channel = receiver_channel_by_vc[0];
// The send relay's transaction ID for its NoC copies (INTER_DOMAIN_RELAY_TRID): no receiver write carries it, but for a
// receive relay's on a router that is also a split owner, where each may wait for the other's
constexpr uint8_t inter_domain_relay_trid = NAMED_CT_ARG("INTER_DOMAIN_RELAY_TRID");
static_assert(!(is_inter_domain_rx_relay || is_inter_domain_rx_relayed) || is_inter_domain_router);
static_assert(!(is_inter_domain_rx_relay && is_inter_domain_rx_relayed), "an aux router owns no plane");
static_assert(!(is_inter_domain_rx_relay && (is_inter_domain_relay || is_inter_domain_scatter)));
static_assert(!(is_inter_domain_rx_relayed && (is_inter_domain_relay || is_inter_domain_scatter)));
static_assert(!is_inter_domain_rx_relay || inter_domain_rx_relay_num_slots > 0);
