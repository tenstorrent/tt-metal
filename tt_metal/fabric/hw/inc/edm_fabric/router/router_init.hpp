// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Init and teardown, the same skeleton for every role. On a two-ERISC router both ERISCs run this file's sequence, each
// doing its own role's part of every phase, and meet at the end of each phase (sync_erisc). The sender ERISC owns the
// sender side (sender channels, worker connections, static connections from upstream routers); the receiver ERISC
// owns the receiver side (receiver channels, downstream connections). The phase number travels in the sync value, so
// the two can never pass different syncs as one.

#include <limits>

#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_erisc_router_transaction_id_tracker.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_router_eth_handshake.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_txq_setup.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/router_data_cache.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/telemetry/fabric_code_profiling.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_utils.h"
#include "hostdevcommon/fabric_router_runtime_args.h"

#include "router_common.hpp"
#include "router_downstream.hpp"
#include "router_round.hpp"
#include "router_telemetry.hpp"

namespace fabric_router {

constexpr bool is_teardown_master = MY_ERISC_ID == 0 || NUM_ACTIVE_ERISCS == 1;  // a single ERISC may be ERISC 1

// ---------------------------------------------------------------------------------------------------------------------
// ERISC sync
// ---------------------------------------------------------------------------------------------------------------------

// Both ERISCs of a router pass every phase together: the teardown master writes the phase, the other answers. No
// termination check here: both see the same termination signal, and one leaving a sync early would leave the other
// waiting for a value that never comes.
__attribute__((noinline)) void sync_erisc(EriscSyncPhase phase) {
    if constexpr (NUM_ACTIVE_ERISCS > 1) {
        const uint32_t start = make_erisc_sync_value(EriscSyncStep::START, phase);
        const uint32_t answer = make_erisc_sync_value(EriscSyncStep::ANSWER, phase);
        if constexpr (is_teardown_master) {
            write_stream_scratch_register<MULTI_RISC_TEARDOWN_SYNC_STREAM_ID>(start);
            while ((read_stream_scratch_register<MULTI_RISC_TEARDOWN_SYNC_STREAM_ID>() & k_erisc_sync_mask) != answer) {
                router_invalidate_l1_cache<ENABLE_RISC_CPU_DATA_CACHE>();
            }
            write_stream_scratch_register<MULTI_RISC_TEARDOWN_SYNC_STREAM_ID>(
                static_cast<uint32_t>(EriscSyncStep::IDLE));
        } else {
            while ((read_stream_scratch_register<MULTI_RISC_TEARDOWN_SYNC_STREAM_ID>() & k_erisc_sync_mask) != start) {
                router_invalidate_l1_cache<ENABLE_RISC_CPU_DATA_CACHE>();
            }
            write_stream_scratch_register<MULTI_RISC_TEARDOWN_SYNC_STREAM_ID>(answer);
        }
    }
}

FORCE_INLINE void postcode(tt::tt_fabric::EDMStatus status) {
    if constexpr (!has_vc1) {
        POSTCODE(status);
    }
}

FORCE_INLINE volatile tt_l1_ptr tt::tt_fabric::EDMStatus* edm_status() {
    return reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::EDMStatus*>(edm_status_ptr_addr);
}

// The init postcodes (EDMStatus), with the phase whose end posts each, in the order host tools and hang capture expect.
// Two name steps this router orders differently; they are kept for that tooling (marked).
constexpr std::pair<EriscSyncPhase, tt::tt_fabric::EDMStatus> phase_postcodes[] = {
    {EriscSyncPhase::STREAMS_SET, tt::tt_fabric::EDMStatus::TXQ_INITIALIZED},
    {EriscSyncPhase::STREAMS_SET, tt::tt_fabric::EDMStatus::STREAM_REG_INITIALIZED},
    {EriscSyncPhase::SETUP_DONE, tt::tt_fabric::EDMStatus::STARTED},
    {EriscSyncPhase::SETUP_DONE, tt::tt_fabric::EDMStatus::DOWNSTREAM_EDM_SETUP_STARTED},
    {EriscSyncPhase::SETUP_DONE, tt::tt_fabric::EDMStatus::EDM_VCS_SETUP_COMPLETE},  // kept for tooling
    {EriscSyncPhase::HANDSHAKE_DONE, tt::tt_fabric::EDMStatus::ETHERNET_HANDSHAKE_COMPLETE},
    {EriscSyncPhase::DOWNSTREAMS_OPEN, tt::tt_fabric::EDMStatus::VCS_OPENED},
    {EriscSyncPhase::CMD_BUFS_SET, tt::tt_fabric::EDMStatus::ROUTING_TABLE_INITIALIZED},  // kept for tooling
    {EriscSyncPhase::CONNECTED, tt::tt_fabric::EDMStatus::INITIALIZATION_COMPLETE},
};

// The end of an init phase: the ERISCs meet, then the phase's postcodes.
template <EriscSyncPhase PHASE>
FORCE_INLINE void finish_phase() {
    sync_erisc(PHASE);
    for_each_index<std::size(phase_postcodes)>([](auto i) {
        if constexpr (phase_postcodes[decltype(i)::value].first == PHASE) {
            postcode(phase_postcodes[decltype(i)::value].second);
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Ethernet TX queues
// ---------------------------------------------------------------------------------------------------------------------

// Keepalive: the TX queues' sequence-update timeout. A TX queue with nothing to send returns its paired RX queue's
// acknowledgements only in a keepalive, so one-way traffic waits on this period once the sender's window is full. The
// teardown master sets it on both queues at init and restores the firmware's values at teardown; 0 (the builder's
// default off Blackhole) leaves the firmware's value.
constexpr uint32_t keepalive_timeout = eth_txq_seq_update_timeout;
constexpr bool sets_keepalive = keepalive_timeout != 0 && is_teardown_master;
#if defined(ARCH_QUASAR)
static_assert(!sets_keepalive, "a Keraunos CCE has no TX-queue registers to set a keepalive in");
#endif
struct FirmwareKeepalive {
    uint32_t sender_queue;
    uint32_t receiver_queue;
};
FirmwareKeepalive firmware_keepalive;  // the firmware's values, restored at teardown

__attribute__((noinline)) void set_keepalive() {
#if !defined(ARCH_QUASAR)  // a Keraunos CCE has no TX-queue registers
    if constexpr (sets_keepalive) {
        firmware_keepalive.sender_queue = eth_txq_reg_read(sender_txq_id, ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT);
        eth_txq_reg_write(sender_txq_id, ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT, keepalive_timeout);
        if constexpr (receiver_txq_id != sender_txq_id) {
            firmware_keepalive.receiver_queue = eth_txq_reg_read(receiver_txq_id, ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT);
            eth_txq_reg_write(receiver_txq_id, ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT, keepalive_timeout);
        }
    }
#endif
}

__attribute__((noinline)) void restore_keepalive() {
#if !defined(ARCH_QUASAR)
    if constexpr (sets_keepalive) {
        eth_txq_reg_write(sender_txq_id, ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT, firmware_keepalive.sender_queue);
        if constexpr (receiver_txq_id != sender_txq_id) {
            eth_txq_reg_write(receiver_txq_id, ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT, firmware_keepalive.receiver_queue);
        }
    }
#endif
}

// EXPERIMENTAL (Blackhole): RX FEC decoder bypass. rx_pcs_Cfg_2 bit 8 skips the RS(544,514) decoder on this link's RX
// side (the TX side still encodes and the link stays up), about 110 ns less per link. A frame with errors is then
// dropped by the MAC (bad FCS) instead of corrected, and the sending TX queue resends it once
// ETH_TXQ_REMOTE_SEQ_TIMEOUT passes without an ack, so the router also shortens that timeout. The teardown master
// applies both at init and restores the firmware's values at teardown; a process that dies without a teardown leaves
// them until a reset.
constexpr bool sets_fec_decoder_bypass = eth_fec_decoder_bypass && is_teardown_master;
constexpr bool sets_resend_timeout = eth_txq_resend_timeout != 0 && is_teardown_master;
#if defined(ARCH_BLACKHOLE)
constexpr uint32_t eth_rx_pcs_cfg_2_addr = 0xFFBA3634;  // rx_pcs_Cfg_2, in the MAC/PCS block at 0xFFBA0000
constexpr uint32_t eth_rx_fec_decoder_bypass_bit = 1u << 8;
#endif
struct FirmwareLinkSettings {
    uint32_t rx_pcs_cfg_2;
    uint32_t sender_queue_resend_timeout;
    uint32_t receiver_queue_resend_timeout;
};
FirmwareLinkSettings firmware_link_settings;  // the firmware's values, restored at teardown

__attribute__((noinline)) void set_link_settings() {
#if defined(ARCH_BLACKHOLE)
    if constexpr (sets_resend_timeout) {
        firmware_link_settings.sender_queue_resend_timeout =
            eth_txq_reg_read(sender_txq_id, ETH_TXQ_REMOTE_SEQ_TIMEOUT);
        eth_txq_reg_write(sender_txq_id, ETH_TXQ_REMOTE_SEQ_TIMEOUT, eth_txq_resend_timeout);
        if constexpr (receiver_txq_id != sender_txq_id) {
            firmware_link_settings.receiver_queue_resend_timeout =
                eth_txq_reg_read(receiver_txq_id, ETH_TXQ_REMOTE_SEQ_TIMEOUT);
            eth_txq_reg_write(receiver_txq_id, ETH_TXQ_REMOTE_SEQ_TIMEOUT, eth_txq_resend_timeout);
        }
    }
    if constexpr (sets_fec_decoder_bypass) {
        volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(eth_rx_pcs_cfg_2_addr);
        firmware_link_settings.rx_pcs_cfg_2 = *cfg;
        *cfg = firmware_link_settings.rx_pcs_cfg_2 | eth_rx_fec_decoder_bypass_bit;
    }
#endif
}

__attribute__((noinline)) void restore_link_settings() {
#if defined(ARCH_BLACKHOLE)
    if constexpr (sets_fec_decoder_bypass) {
        *reinterpret_cast<volatile uint32_t*>(eth_rx_pcs_cfg_2_addr) = firmware_link_settings.rx_pcs_cfg_2;
    }
    if constexpr (sets_resend_timeout) {
        eth_txq_reg_write(
            sender_txq_id, ETH_TXQ_REMOTE_SEQ_TIMEOUT, firmware_link_settings.sender_queue_resend_timeout);
        if constexpr (receiver_txq_id != sender_txq_id) {
            eth_txq_reg_write(
                receiver_txq_id, ETH_TXQ_REMOTE_SEQ_TIMEOUT, firmware_link_settings.receiver_queue_resend_timeout);
        }
    }
#endif
}

// Zeroes one block of L1 credit counters (a word per sender channel): this router's receiver's first-level-ack and
// completion counts, which its credit frames carry to the remote sender, or the block where the remote receiver's
// credit frames land for this router's sender.
FORCE_INLINE void zero_credit_counters(size_t block_addr) {
    for (size_t i = 0; i < NUM_SENDER_CHANNELS; i++) {
        reinterpret_cast<volatile uint32_t*>(block_addr)[i] = 0;
    }
}

__attribute__((noinline)) void init_txqs() {
    eth_txq_set_data_packet_accept_ahead(sender_txq_id, DEFAULT_NUM_ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD);
    set_keepalive();
    set_link_settings();
    if constexpr (receiver_txq_id != sender_txq_id) {
        if constexpr (is_receiver_role) {
            // The receiver's queue carries completion credits; its counters start at 0. The block holds a count per
            // remote sender channel (every credit frame carries all of them), so all of them are zeroed.
            eth_enable_packet_mode(receiver_txq_id);
            zero_credit_counters(local_receiver_ack_counters_base_address);
            zero_credit_counters(local_receiver_completion_counters_base_address);
            eth_txq_set_data_packet_accept_ahead(receiver_txq_id, DEFAULT_NUM_ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD);
        }
        if constexpr (is_sender_role) {
            zero_credit_counters(to_sender_remote_ack_counters_base_address);
            zero_credit_counters(to_sender_remote_completion_counters_base_address);
        }
    } else if constexpr (any_vc_uses_counter_credits) {
        // Counter credits on the one TX queue (a single-ERISC router): both blocks start at 0 here, since the host
        // clears them only for two-TXQ routers. Before the handshake, so the remote router's first frame comes after.
        zero_credit_counters(local_receiver_ack_counters_base_address);
        zero_credit_counters(local_receiver_completion_counters_base_address);
        zero_credit_counters(to_sender_remote_ack_counters_base_address);
        zero_credit_counters(to_sender_remote_completion_counters_base_address);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Telemetry block
// ---------------------------------------------------------------------------------------------------------------------

__attribute__((noinline)) void init_telemetry_block() {
    volatile tt_l1_ptr FabricTelemetry* telemetry = telemetry_block();
    const auto& routing_table = l1_routing_table();
    memset(const_cast<FabricTelemetry*>(telemetry), 0, sizeof(FabricTelemetry));
    telemetry->static_info.mesh_id = routing_table.my_mesh_id;
    telemetry->static_info.device_id = routing_table.my_device_id;
    telemetry->static_info.direction = static_cast<uint8_t>(my_direction);
    telemetry->static_info.version = FABRIC_TELEMETRY_VERSION;
    telemetry->static_info.fabric_config = 0;
    telemetry->static_info.channel_in_use = 1;  // routers are built only on the control plane's fabric channels
    telemetry->static_info.neighbor_mesh_id = 0xFFFF;  // set at the handshake
    telemetry->static_info.neighbor_device_id = 0xFF;
    telemetry->static_info.supported_stats = static_cast<DynamicStatistics>(
        DynamicStatistics::BANDWIDTH | DynamicStatistics::ROUTER_STATE | DynamicStatistics::HEARTBEAT_TX |
        DynamicStatistics::HEARTBEAT_RX);
    if constexpr (NUM_ACTIVE_ERISCS > 1) {
        telemetry->dynamic_info.erisc[MY_ERISC_ID].router_state = RouterState::INITIALIZING;
    } else {
        telemetry->dynamic_info.erisc[0].router_state = RouterState::INITIALIZING;
        telemetry->dynamic_info.erisc[1].router_state = RouterState::INITIALIZING;
    }
}

// The prologue, before the first phase: the channel-trimming capture's record cleared, the router state INITIALIZING,
// the RISC's L1 data cache off (the NoC and the remote router write the L1 the router reads), the telemetry block's
// static info and the telemetry counts, and the code profiler's buffer cleared.
FORCE_INLINE void init_router() {
    if constexpr (ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE) {
        channel_trimming_usage_recorder.reset();
    }
    postcode(tt::tt_fabric::EDMStatus::INITIALIZATION_STARTED);
    router_state()->state = RouterState::INITIALIZING;
    set_l1_data_cache<ENABLE_RISC_CPU_DATA_CACHE>();
    init_telemetry_block();
    telemetry::init();
    if constexpr (code_profiling_enabled_timers_bitfield != 0) {
        clear_code_profiling_buffer(code_profiling_buffer_base_addr);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Runtime args
// ---------------------------------------------------------------------------------------------------------------------

// A relaying inter-domain router's relay connection (router_inter_domain_relay.hpp).
using InterDomainRelayArgs = tt::tt_fabric::RouterInterDomainRelay;
// An aux router's or its owner's receive relay (scenario 4; router_receiver.hpp).
using InterDomainReceiveRelayArgs = tt::tt_fabric::RouterInterDomainReceiveRelay;

// The router's runtime args, in the order walk_router_runtime_args (hostdevcommon/fabric_router_runtime_args.h) gives,
// each block only on an ERISC whose role reads it: for the sender role, the sender-channel connection semaphores and
// producer-cursor blocks; for the receiver role, per VC the downstream connections (see DownstreamArgs; VC1's only on
// VC1 routers, VC2's only where it forwards), then the downstream teardown semaphores (VC0's connections, then VC1's,
// then VC2's), then the UDM relay block; then for the sender role (a relaying or splitting inter-domain router's) the
// inter-domain relay block; then for the receiver role (an aux router's or its owner's) the receive relay block. A
// field of a role this ERISC doesn't have is left unset.
struct RuntimeArgs : tt::tt_fabric::RouterRuntimeArgStorage<
                         MAX_NUM_SENDER_CHANNELS,
                         NUM_DOWNSTREAM_SENDERS_VC0,
                         NUM_DOWNSTREAM_SENDERS_VC1,
                         NUM_DOWNSTREAM_SENDERS_VC2,
                         udm_mode> {
    DownstreamArgs vc0() const { return of(vc0_args, 0); }
    DownstreamArgs vc1() const { return of(vc1_args, NUM_DOWNSTREAM_SENDERS_VC0); }
    DownstreamArgs vc2() const { return of(vc2_args, NUM_DOWNSTREAM_SENDERS_VC0 + NUM_DOWNSTREAM_SENDERS_VC1); }
    template <size_t VC>
    DownstreamArgs of_vc() const {
        if constexpr (VC == 0) {
            return vc0();
        } else if constexpr (VC == 1) {
            return vc1();
        } else {
            return vc2();
        }
    }

private:
    template <size_t N>
    DownstreamArgs of(const tt::tt_fabric::RouterDownstreamBlock<N>& a, size_t first_teardown_sem) const {
        return {
            a.mask & ((1u << max_downstreams) - 1),
            a.first_slot_addrs.data(),
            a.location_info.data(),
            a.registration.data(),
            teardown_sems.data() + first_teardown_sem,
            a.noc_x,
            a.noc_y};
    }
};

// The walk's visitor on the router: each word read from the runtime-arg area in turn. The router's shape sizes both the
// walk and RuntimeArgs' arrays, so every index is in range.
struct RuntimeArgReader {
    size_t next = 0;

    template <typename Array>
    FORCE_INLINE void array(tt::tt_fabric::RouterRuntimeArgLabel, Array& values, uint32_t count) {
        for (uint32_t k = 0; k < count; k++) {
            values[k] = get_arg_val<uint32_t>(next++);
        }
    }
    template <typename T>
    FORCE_INLINE void word(tt::tt_fabric::RouterRuntimeArgLabel, T& value) {
        value = get_arg_val<uint32_t>(next++);
    }
};

__attribute__((noinline)) void read_runtime_args(RuntimeArgs& a) {
    RuntimeArgReader reader;
    tt::tt_fabric::walk_router_runtime_args(
        reader, a, router_shape, tt::tt_fabric::RouterRoles{is_sender_role, is_receiver_role});
    // The connection semaphores and producer-cursor blocks are kept in this router's own view.
    if constexpr (is_sender_role) {
        a.connection_semaphores = router_l1(a.connection_semaphores);
        a.producer_cursors = router_l1(a.producer_cursors);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Handshakes
// ---------------------------------------------------------------------------------------------------------------------

// The Ethernet handshake with the remote router, then (with the host's start signal) the handshake among this chip's
// routers: the local master collects every router's arrival, releases them, and passes on READY_FOR_TRAFFIC.
// Compiled for size: it runs once, and at -O3 it takes 0.6-0.8 KB more code space in every image that sends it.
__attribute__((noinline, optimize("Os"))) void run_handshakes() {
    if constexpr (enable_ethernet_handshake) {
        const auto& routing_table = l1_routing_table();
        auto* termination = termination_signal();
#ifdef KERAUNOS_CCE
        if constexpr (wait_for_host_signal && is_local_handshake_master) {
            // A subordinate adds to the counter only once armed: an add that landed before this reset would be lost.
            internal_::cce_tile_counter::reset(local_handshake_tile_counter, num_local_edms - 1);
            notify_subordinate_routers(
                edm_channels_mask,
                local_handshake_master_eth_chan,
                router_l1_offset(edm_local_sync_ptr_addr),
                local_handshake_counter_armed);
        }
#endif
        if constexpr (!is_inter_domain_router) {
            if constexpr (is_handshake_sender) {
                erisc::datamover::handshake::fabric_sender_side_handshake<ENABLE_RISC_CPU_DATA_CACHE>(
                    handshake_addr,
                    routing_table.my_mesh_id,
                    routing_table.my_device_id,
                    termination,
                    DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT);
            } else {
                erisc::datamover::handshake::fabric_receiver_side_handshake<ENABLE_RISC_CPU_DATA_CACHE>(
                    handshake_addr,
                    routing_table.my_mesh_id,
                    routing_table.my_device_id,
                    termination,
                    DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT);
            }
            auto* info =
                reinterpret_cast<volatile tt_l1_ptr erisc::datamover::handshake::handshake_info_t*>(handshake_addr);
            auto* telemetry = telemetry_block();
            telemetry->static_info.neighbor_mesh_id = info->neighbor_mesh_id;
            telemetry->static_info.neighbor_device_id = info->neighbor_device_id;
        }
        *edm_status() = tt::tt_fabric::EDMStatus::REMOTE_HANDSHAKE_COMPLETE;

        if constexpr (wait_for_host_signal) {
            // Another router's word is named by its plain offset; this router polls its own through its own view.
            const uint32_t sync = edm_local_sync_ptr_addr;
            if constexpr (is_local_handshake_master) {
                wait_for_notification<ENABLE_RISC_CPU_DATA_CACHE>(
                    local_handshake_count_addr, num_local_edms - 1, termination);
                // The master's notification to itself goes through its own view, not the plain offset: on a Keraunos
                // CCE that store must be uncached, as its line also holds the termination word, and the NoC routes
                // take the other routers' words from the SRAM offset of either view.
                notify_subordinate_routers(
                    edm_channels_mask, std::numeric_limits<uint32_t>::max(), sync, num_local_edms);
            } else {
#ifdef KERAUNOS_CCE
                wait_for_notification<ENABLE_RISC_CPU_DATA_CACHE>(sync, local_handshake_counter_armed, termination);
                internal_::cce_tile_counter::add(local_handshake_master_counter_addr, 1);
#else
                notify_master_router(local_handshake_master_eth_chan, router_l1_offset(sync));
#endif
                wait_for_notification<ENABLE_RISC_CPU_DATA_CACHE>(sync, num_local_edms, termination);
            }
            *edm_status() = tt::tt_fabric::EDMStatus::LOCAL_HANDSHAKE_COMPLETE;
            wait_for_notification<ENABLE_RISC_CPU_DATA_CACHE>(
                edm_status_ptr_addr, tt::tt_fabric::EDMStatus::READY_FOR_TRAFFIC, termination);
            if constexpr (is_local_handshake_master) {
                notify_subordinate_routers(
                    edm_channels_mask,
                    local_handshake_master_eth_chan,
                    router_l1_offset(edm_status_ptr_addr),
                    tt::tt_fabric::EDMStatus::READY_FOR_TRAFFIC);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Teardown
// ---------------------------------------------------------------------------------------------------------------------

// Receiver channel CH's transaction IDs (RX_CH_NUM_TRIDS[CH] of them from RX_CH_TRID_STARTS[CH]; the receiver tags
// its slots' commands with the same IDs, CompletionGroupTrids) as the library's tracker, used here only to wait for all
// of them.
template <size_t CH>
using TeardownTrids = WriteTransactionIdTracker<
    RECEIVER_NUM_BUFFERS_ARRAY[CH],
    RX_CH_NUM_TRIDS[CH],
    RX_CH_TRID_STARTS[CH],
    tt::tt_fabric::edm_to_local_chip_noc,
    tt::tt_fabric::edm_to_downstream_noc>;

// Waits on every transaction ID of receiver channel CH, when this ERISC services it.
template <size_t CH>
FORCE_INLINE void wait_for_channel_transactions() {
    if constexpr (is_receiver_channel_serviced[CH]) {
        TeardownTrids<CH>{}.all_buffer_slot_transactions_acked();
    }
}

// Cold (optimized for size): it runs once, at termination.
__attribute__((noinline, cold)) void teardown() {
    sync_erisc(EriscSyncPhase::TEARDOWN_START);
    for_each_index<NUM_RECEIVER_CHANNELS>([](auto ch) { wait_for_channel_transactions<decltype(ch)::value>(); });
    static_assert(noc_mode != DM_DYNAMIC_NOC, "Dynamic noc mode not supported");
    ncrisc_noc_counters_init();  // the router's writes do not all update the software counters
    sync_erisc(EriscSyncPhase::TRANSACTIONS_DONE);
    if constexpr (wait_for_host_signal && is_local_handshake_master) {
        auto* termination = termination_signal();
        notify_subordinate_routers(
            edm_channels_mask,
            local_handshake_master_eth_chan,
            router_l1_offset(termination_signal_addr),
            *termination);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#if defined(ARCH_BLACKHOLE)
    noc_clear_packet_tags(noc_index);  // tagged writes do not reset the command buffers' transaction IDs
#endif
    sync_erisc(EriscSyncPhase::TEARDOWN_DONE);
    restore_link_settings();
    restore_keepalive();
    if constexpr (is_teardown_master) {
        *edm_status() = tt::tt_fabric::EDMStatus::TERMINATED;
    }
}

}  // namespace fabric_router
