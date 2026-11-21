// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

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

FORCE_INLINE void drain() {
    while (!sync_requested(EriscSyncPhase::DRAINED)) {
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
    }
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

FORCE_INLINE void run_routing_now_and_then(uint32_t& polls) {
    if (polls++ == POLLS_PER_ROUTING_RUN) {
        polls = 0;
        fabric_run_routing();
    }
}

FORCE_INLINE bool drain() {
    set_inter_domain_state(InterDomainState::DRAIN);
    uint32_t polls = 0;
    while (!terminating()) {
        if (inter_domain_command() == InterDomainCommand::CONNECT) {
            set_inter_domain_state(InterDomainState::CONNECT);
            return true;
        }
        run_routing_now_and_then(polls);
    }
    return false;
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

__attribute__((noinline, cold)) bool connect() {
    using namespace erisc::datamover::handshake;
    auto* c = inter_domain_control();
    c->peer_marker = 0;
    // every VC sends into the peer's VC2 receiver channel, wherever its layout put it. Its slots may be smaller than
    // this router's (a packet too large for one goes as pieces, as many slots as it takes) or larger.
    const uint32_t first = c->peer_vc2_receiver_addr;
    const uint32_t slots = c->peer_vc2_receiver_slots;
    const uint32_t slot_size = c->peer_max_packet_size_bytes;
    bool connected = c->peer_domain_id != c->local_domain_id && slot_size > split_send::header_size &&
                     PeerReceiverChannelProgress::encodable(first, slots, slot_size);
    if (connected) {
        const uint32_t most_pieces = split_send::set_peer(slot_size);
        connected = slots >= most_slots_to_send + most_pieces - 1;
    }
    if (connected) {
        PeerReceiverChannelProgress::set_peer(first, slots, slot_size);
        const auto& rt = l1_routing_table();
        const auto aborted = [] { return terminating() || inter_domain_command() == InterDomainCommand::ABORT; };
        if (c->local_domain_id < c->peer_domain_id) {
            fabric_sender_side_handshake<ENABLE_RISC_CPU_DATA_CACHE>(
                handshake_addr,
                rt.my_mesh_id,
                rt.my_device_id,
                termination_signal(),
                DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT,
                aborted);
        } else {
            fabric_receiver_side_handshake<ENABLE_RISC_CPU_DATA_CACHE>(
                handshake_addr,
                rt.my_mesh_id,
                rt.my_device_id,
                termination_signal(),
                DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT,
                aborted);
        }
        auto* info = reinterpret_cast<volatile tt_l1_ptr handshake_info_t*>(handshake_addr);
        connected = info->local_value == MAGIC_HANDSHAKE_VALUE;
        if (connected) {
            telemetry_block()->static_info.neighbor_mesh_id = info->neighbor_mesh_id;
            telemetry_block()->static_info.neighbor_device_id = info->neighbor_device_id;
        }
    }
    if (connected) {
        c->connects++;
    } else {
        c->connect_failures++;
    }
    set_inter_domain_state(connected ? InterDomainState::SERVICE_TRAFFIC : InterDomainState::DRAIN);
    c->command = InterDomainCommand::NONE;
    return connected;
}

FORCE_INLINE bool start_disconnect() {
    if (terminating()) {
        return false;
    }
    set_inter_domain_state(InterDomainState::DISCONNECT);
    return true;
}

__attribute__((noinline, cold)) void exchange_markers() {
    auto* c = inter_domain_control();
    if (inter_domain_command() == InterDomainCommand::DISCONNECT) {
        c->marker[0] = c->connects;
        SenderLinkTransport::send_with_context_switch(
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&c->marker[0])),
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&c->peer_marker)),
            PACKET_WORD_SIZE_BYTES);
        set_inter_domain_state(InterDomainState::WAIT_PEER_MARKER);
        uint32_t polls = 0;
        while (c->peer_marker == 0 && inter_domain_command() != InterDomainCommand::FORCE_DISCONNECT &&
               !terminating()) {
            run_routing_now_and_then(polls);
        }
    }
    c->peer_marker = 0;
    c->command = InterDomainCommand::NONE;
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
        if constexpr (is_teardown_master) {
            on = sender::drain();
        } else {
            receiver::drain();
        }
        if (!finish_step<EriscSyncPhase::DRAINED>(on, InterDomainState::CONNECT)) {
            break;
        }
        if constexpr (is_teardown_master) {
            on = sender::connect();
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
            sender::exchange_markers();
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
