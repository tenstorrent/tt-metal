// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "router_init.hpp"
#include "router_receiver.hpp"
#include "router_sender.hpp"

namespace fabric_router {

FORCE_INLINE bool sync_requested(EriscSyncPhase phase) {
    return (read_stream_scratch_register<MULTI_RISC_TEARDOWN_SYNC_STREAM_ID>() & k_erisc_sync_mask) ==
           make_erisc_sync_value(EriscSyncStep::START, phase);
}

template <EriscSyncPhase PHASE>
FORCE_INLINE bool finish_step(bool outcome, InterDomainState s) {
    if constexpr (!is_teardown_master) {
        while (!sync_requested(PHASE)) {
        }
        outcome = inter_domain_control()->state == s;
    }
    sync_erisc(PHASE);
    return outcome;
}

}  // namespace fabric_router

namespace fabric_router::receiver {

// Whether receiver channel `rx` is the receive relay (an owner's, scenario 4): a credit loop with the aux router on this
// chip, which carries on across connects and disconnects, so its arrivals are neither drained nor reset with the link.
template <size_t RX>
constexpr bool is_receive_relay_channel() {
    return runs_receive_relay && RX == ReceiverChannel<kReceiveRelayKey>::rx;
}

// DRAINED marks the handoff between discarding arrivals and preparing the receiver for the next session.
FORCE_INLINE void drain() {
    bool requested;
    do {
        requested = sync_requested(EriscSyncPhase::DRAINED);
        for_each_index<NUM_RECEIVER_CHANNELS>([](auto rx) {
            if constexpr (!is_receive_relay_channel<decltype(rx)::value>()) {
                constexpr uint32_t stream = to_receiver_packets_sent_streams[decltype(rx)::value];
                const uint32_t n = read_stream_count<stream>();
                if (n != 0) {
                    inter_domain_control()->drained_packets += n;
                    increment_local_update_ptr_val<stream>(-static_cast<int32_t>(n));
                }
            }
        });
    } while (!requested);
}

__attribute__((noinline, cold)) void reset_link() {
    zero_credit_counters(local_receiver_ack_counters_base_address);
    zero_credit_counters(local_receiver_completion_counters_base_address);
    for_each_index<NUM_RECEIVER_CHANNELS>([](auto rx) {
        if constexpr (!is_receive_relay_channel<decltype(rx)::value>()) {
            init_stream_if_used<to_receiver_packets_sent_streams[decltype(rx)::value]>(0);
        }
    });
}

}  // namespace fabric_router::receiver

namespace fabric_router::sender {

__attribute__((noinline)) void restart_worker_channels(
    const std::array<uint32_t, MAX_NUM_SENDER_CHANNELS>& connection_semaphores,
    const std::array<uint32_t, MAX_NUM_SENDER_CHANNELS>& producer_cursors) {
    for_each_index<NUM_SENDER_CHANNELS>([&](auto i) {
        constexpr size_t CH = decltype(i)::value;
        if constexpr (is_sender_channel_serviced[CH] && is_sender_channel_worker[CH]) {
            reset_connection<CH>(connection_semaphores, producer_cursors);
            init_ptr_val<SenderChannel<CH>::free_slots_stream>(SENDER_NUM_BUFFERS_ARRAY[CH]);
            SenderChannelInterfaces::start_one<CH>(connection_semaphores);
        }
    });
}

// The teardown master yields to routing after limit polls and restarts its local count.
FORCE_INLINE void run_routing_now_and_then(uint32_t& polls, uint32_t limit = POLLS_PER_ROUTING_RUN) {
    if (polls++ == limit) {
        polls = 0;
        fabric_run_routing();
    }
}

// Publishes DRAIN and waits for a numbered CONNECT, acknowledging other requests without leaving DRAIN.
// Returns zero at termination.
FORCE_INLINE uint32_t drain() {
    auto* c = inter_domain_control();
    set_inter_domain_state(InterDomainState::DRAIN);
    uint32_t polls = 0;
    while (!terminating()) {
        const uint32_t request = inter_domain_request();
        if (inter_domain_request_pending(request, c->command_ack)) {
            if (inter_domain_command_of(request) == InterDomainCommand::CONNECT) {
                set_inter_domain_state(InterDomainState::CONNECT);
                return request;
            }
            c->command_ack = request;
        }
        run_routing_now_and_then(polls);
    }
    return 0;
}

// The most remote slots a sender channel waits to have free before it sends (SenderChannel::remote_free_slots_to_send):
// the peer's receiver needs that many
constexpr uint32_t most_slots_to_send = [] {
    uint32_t most = 1;
    for (size_t ch = 0; ch < NUM_SENDER_CHANNELS; ch++) {
        if (enable_deadlock_avoidance && sender_channel_is_traffic_injection_channel[ch] &&
            vc_of_sender_channel(ch) < BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS.size()) {
            most = std::max<uint32_t>(
                most, BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS[vc_of_sender_channel(ch)]);
        }
    }
    return most;
}();

// The peer's TX queue and the corresponding local RX queue share an index.
FORCE_INLINE bool rx_queue_committed(uint32_t txq) {
#ifdef ARCH_BLACKHOLE
    return eth_rxq_reg_read(txq, ETH_RXQ_OUTSTANDING_WR_CNT) == 0;
#else
    static_assert(!is_inter_domain_router, "the connect reads ETH_RXQ_OUTSTANDING_WR_CNT, defined for Blackhole only");
    return true;
#endif
}

// Completion takes precedence over concurrent cancellation.
template <typename Done, typename Aborted>
FORCE_INLINE bool wait_until(Done done, Aborted aborted) {
    uint32_t polls = 0;
    while (!done()) {
        if (aborted()) {
            return false;
        }
        run_routing_now_and_then(polls);
    }
    return true;
}

// Exchanges the shared connection ID on the credit queue to establish a boundary between credit updates from
// successive sessions. Returns false if the request is cancelled or the sender mailbox changes.
template <typename Aborted>
FORCE_INLINE bool exchange_flags(uint32_t connection_id, Aborted aborted) {
    using namespace erisc::datamover::handshake;
    auto* c = inter_domain_control();
    auto* info = reinterpret_cast<volatile tt_l1_ptr handshake_info_t*>(handshake_addr);
    const auto cancelled = [=] { return aborted() || !has_connection_id(info, connection_id); };
    // The disconnect marker and connect flag share a transmit line but occupy separate words.
    ckernel::store_blocking(&c->marker[1], connection_id);
    return !cancelled() &&
           ReceiverLinkTransport::send_with_context_switch(
               reinterpret_cast<uint32_t>(&c->marker[0]),
               reinterpret_cast<uint32_t>(&c->peer_flag_reserved),
               PACKET_WORD_SIZE_BYTES,
               cancelled) &&
           wait_until(
               [=] {
                   return flag_landed(
                       info, &c->peer_flag, connection_id, [] { return rx_queue_committed(receiver_txq_id); });
               },
               cancelled);
}

FORCE_INLINE bool abandoned(uint32_t request) { return terminating() || inter_domain_request() != request; }

// The receiver keeps draining until the sender queue handshake completes. Returns false if the connection ID or
// peer layout is invalid, the request is replaced, or the router terminates.
__attribute__((noinline, cold)) bool meet_peer(uint32_t request, uint32_t connection_id) {
    using namespace erisc::datamover::handshake;
    auto* c = inter_domain_control();
    c->peer_flag = 0;
    c->oversized_drops = 0;
    // every VC sends into the peer's VC2 receiver channel, wherever its layout put it. Its slots may be smaller than
    // this router's (a packet too large for one goes as pieces, as many slots as it takes) or larger.
    const uint32_t first = c->peer_vc2_receiver_addr;
    const uint32_t slots = c->peer_vc2_receiver_slots;
    const uint32_t slot_size = c->peer_max_packet_size_bytes;
    bool connected = connection_id != 0 && c->peer_domain_id != c->local_domain_id &&
                     slot_size > split_send::header_size &&
                     PeerReceiverChannelProgress::encodable(first, slots, slot_size);
    if (connected) {
        const uint32_t most_pieces = split_send::set_peer(slot_size);
        connected = slots >= most_slots_to_send + most_pieces - 1;
    }
    if (connected) {
        PeerReceiverChannelProgress::set_peer(first, slots, slot_size);
        const auto& rt = l1_routing_table();
        const auto aborted = [request] { return abandoned(request); };
        auto* info = init_handshake_info(handshake_addr, rt.my_mesh_id, rt.my_device_id);
        ckernel::store_blocking(&info->scratch[3], 0u);
        ckernel::store_blocking(&info->scratch[2], connection_id);
        const auto send = [info, aborted] {
            return !aborted() && SenderLinkTransport::send_with_context_switch(
                                     reinterpret_cast<uint32_t>(&info->scratch[0]),
                                     reinterpret_cast<uint32_t>(&info->local_value),
                                     PACKET_WORD_SIZE_BYTES,
                                     aborted);
        };
        uint32_t polls = 0;
        const bool peer_ready = exchange_connection_id(
            info,
            connection_id,
            c->local_domain_id < c->peer_domain_id,
            DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT,
            send,
            [] { return rx_queue_committed(sender_txq_id); },
            [&] {
                run_routing_now_and_then(polls, DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT);
                invalidate_l1_cache();
                return !aborted();
            });
        if (peer_ready) {
            telemetry_block()->static_info.neighbor_mesh_id = info->neighbor_mesh_id;
            telemetry_block()->static_info.neighbor_device_id = info->neighbor_device_id;
        }
        return peer_ready;
    }
    return false;
}

// Completes the credit exchange for a nonzero ID after the sender handshake, or records a failed CONNECT for
// zero. Acknowledges the request on either outcome. The hosts coordinate the two local outcomes.
__attribute__((noinline, cold)) bool connect(uint32_t request, uint32_t connection_id) {
    auto* c = inter_domain_control();
    const auto aborted = [request] { return abandoned(request); };
    c->peer_marker = 0;
    const bool connected = connection_id != 0 && !aborted() && exchange_flags(connection_id, aborted);
    if (connected) {
        zero_credit_counters(to_sender_remote_ack_counters_base_address);
        zero_credit_counters(to_sender_remote_completion_counters_base_address);
        c->connects++;
    } else {
        c->connect_failures++;
    }
    set_inter_domain_state(connected ? InterDomainState::SERVICE_TRAFFIC : InterDomainState::DRAIN);
    ckernel::store_blocking(&c->command_ack, request);
    return connected;
}

FORCE_INLINE bool start_disconnect() {
    if (terminating()) {
        return false;
    }
    set_inter_domain_state(InterDomainState::DISCONNECT);
    return true;
}

FORCE_INLINE bool forced(uint32_t request) {
    return inter_domain_command_of(request) == InterDomainCommand::FORCE_DISCONNECT &&
           inter_domain_request_pending(request, inter_domain_control()->command_ack);
}

// A graceful disconnect sends a marker and waits for the peer's. A pending FORCE_DISCONNECT or termination
// interrupts both waits. Only the teardown master acknowledges the resulting request.
// connection_id is the active session's nonzero marker payload.
__attribute__((noinline, cold)) void exchange_markers(uint32_t connection_id) {
    auto* c = inter_domain_control();
    uint32_t request = inter_domain_request();
    if (inter_domain_command_of(request) == InterDomainCommand::DISCONNECT) {
        const auto given_up = [&request] {
            request = inter_domain_request();
            return terminating() || forced(request);
        };
        ckernel::store_blocking(&c->marker[0], connection_id);
        const bool sent = SenderLinkTransport::send_with_context_switch(
            reinterpret_cast<uint32_t>(&c->marker[0]),
            reinterpret_cast<uint32_t>(&c->peer_marker),
            PACKET_WORD_SIZE_BYTES,
            given_up);
        set_inter_domain_state(InterDomainState::WAIT_PEER_MARKER);
        if (sent) {
            wait_until([c] { return c->peer_marker != 0; }, given_up);
        }
    }
    c->peer_marker = 0;
    c->command_ack = request;
}

// A forwarding channel's slots not yet credited back to its upstream router, credited; its counts restarted. One copy
// for every channel.
__attribute__((noinline, cold)) void return_forwarding_slots(
    SenderChannelProgress& progress, uint64_t upstream_free_slots_addr, bool first_level_ack) {
    const uint32_t returned = first_level_ack ? progress.first_level_acked : progress.completed;
    if (progress.sent != returned) {
        noc_inline_dw_write<InlineWriteDst::REG, true>(
            upstream_free_slots_addr,
            pack_value_for_inc_on_write_stream_reg_write(progress.sent - returned),
            INLINE_WRITE_ALL_BYTES,
            tt::tt_fabric::worker_handshake_noc);
    }
    progress.sent = progress.completed = progress.first_level_acked = 0;
    progress.pieces_completed = {};
}

__attribute__((noinline, cold)) void reset_link(const RuntimeArgs& args) {
    zero_credit_counters(to_sender_remote_ack_counters_base_address);
    zero_credit_counters(to_sender_remote_completion_counters_base_address);
    restart_worker_channels(args.connection_semaphores, args.producer_cursors);
    for_each_index<NUM_SENDER_CHANNELS>([](auto i) {
        constexpr size_t CH = decltype(i)::value;
        if constexpr (((SenderChannels::forwarding_channels >> CH) & 1u) != 0) {
            auto& state = carried_forwarding.template get<CH>();
            return_forwarding_slots(state.progress, state.upstream_free_slots_addr, SenderChannel<CH>::first_level_ack);
        }
        if constexpr (is_sender_channel_serviced[CH]) {
            split_send::clear(split_send::ledger_of<CH>());
        }
    });
}

}  // namespace fabric_router::sender

namespace fabric_router {

template <typename Loop>
FORCE_INLINE void run_inter_domain(const RuntimeArgs& args, Loop&& loop) {
    for (;;) {
        bool on = false;
        uint32_t request = 0;
        uint32_t connection_id = 0;
        if constexpr (is_teardown_master) {
            request = sender::drain();
            on = request != 0;
            if (on) {
                connection_id = inter_domain_control()->connection_id;
                if (!sender::meet_peer(request, connection_id)) {
                    connection_id = 0;
                }
            }
        } else {
            receiver::drain();
        }
        if (!finish_step<EriscSyncPhase::DRAINED>(on, InterDomainState::CONNECT)) {
            break;
        }
        if constexpr (is_teardown_master) {
            on = sender::connect(request, connection_id);
        }
        if (!finish_step<EriscSyncPhase::PEER_CONNECTED>(on, InterDomainState::SERVICE_TRAFFIC)) {
            continue;
        }
        loop();
        if constexpr (is_teardown_master) {
            on = sender::start_disconnect();
        }
        if (!finish_step<EriscSyncPhase::SERVICE_DONE>(on, InterDomainState::DISCONNECT)) {
            break;
        }
        init_context_switch_state();
        if constexpr (is_teardown_master) {
            sender::exchange_markers(connection_id);
        }
        sync_erisc(EriscSyncPhase::MARKERS_EXCHANGED);
        if constexpr (is_receiver_role) {
            receiver::reset_link();
        }
        if constexpr (is_sender_role) {
            sender::reset_link(args);
        }
    }
}

}  // namespace fabric_router
