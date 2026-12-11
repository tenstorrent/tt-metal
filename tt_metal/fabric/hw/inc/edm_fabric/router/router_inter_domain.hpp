// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "router_init.hpp"
#include "router_receiver.hpp"
#include "router_sender.hpp"

namespace fabric_router {

FORCE_INLINE bool sync_requested(Phase phase) {
    return (read_stream_scratch_register<MULTI_RISC_TEARDOWN_SYNC_STREAM_ID>() & 0x1FFF) ==
           (0x0A00 | static_cast<uint32_t>(phase));
}

template <Phase PHASE>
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

// Passes until the DRAINED sync is requested and one pass after it: what arrived before the request is counted.
FORCE_INLINE void drain() {
    bool requested;
    do {
        requested = sync_requested(Phase::DRAINED);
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

FORCE_INLINE void run_routing_now_and_then(uint32_t& polls) {
    if (polls++ == POLLS_PER_ROUTING_RUN) {
        polls = 0;
        fabric_run_routing();
    }
}

static_assert(
    !is_inter_domain_router || !is_teardown_master || is_sender_role,
    "the inter-domain life cycle's ERISC drains the forwarding channels");

// A forwarding channel's held packets, dropped unread: its free-slots register raised back to its slot count, the
// upstream router credited, the next slot to send from moved past them, and the count added to sender_drained_packets.
// One copy for every channel.
__attribute__((noinline, cold)) void drop_held_packets(
    uint32_t free_slots_stream,
    uint32_t num_slots,
    uint32_t first_slot_addr,
    uint32_t last_slot_addr,
    SenderChannelProgress& progress,
    uint64_t upstream_free_slots_addr) {
    const uint32_t free_slots =
        NOC_STREAM_READ_REG(free_slots_stream, STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX) & stream_count_mask;
    const uint32_t n = (num_slots - free_slots) & stream_count_mask;
    if (n == 0) {
        return;
    }
    increment_local_update_ptr_val(free_slots_stream, n);
    if (upstream_free_slots_addr != 0) {  // 0: no upstream router connected (a channel forced on by trimming)
        noc_inline_dw_write<InlineWriteDst::REG, true>(
            upstream_free_slots_addr,
            pack_value_for_inc_on_write_stream_reg_write(n),
            INLINE_WRITE_ALL_BYTES,
            tt::tt_fabric::worker_handshake_noc);
    }
    uint32_t slot = progress.next_slot_addr;
    for (uint32_t i = 0; i < n; i++) {
        slot = slot_after(slot, first_slot_addr, last_slot_addr - first_slot_addr);
    }
    progress.next_slot_addr = slot;
    inter_domain_control()->sender_drained_packets += n;
}

FORCE_INLINE void drop_forwarded_packets() {
    for_each_index<NUM_SENDER_CHANNELS>([](auto i) {
        constexpr size_t CH = decltype(i)::value;
        if constexpr (((SenderChannels::forwarding_channels >> CH) & 1u) != 0) {
            drop_held_packets(
                SenderChannel<CH>::free_slots_stream,
                SenderChannel<CH>::num_slots,
                SenderChannel<CH>::first_slot_addr,
                SenderChannel<CH>::last_slot_addr,
                carried_forwarding.template get<CH>().progress,
                ForwardingChannel<CH>::upstream_free_slots_addr());
        }
    });
}

// DRAIN: the forwarding channels are dropped on every pass, before the command word is read, so no packet held when
// CONNECT is read is sent into the connection. A pending request other than CONNECT is finished where it is read: the
// router is already where it asks it to be. Returns the pending CONNECT request word, in state CONNECT, or 0 on
// termination.
FORCE_INLINE uint32_t drain() {
    auto* c = inter_domain_control();
    set_inter_domain_state(InterDomainState::DRAIN);
    uint32_t polls = 0;
    while (!terminating()) {
        drop_forwarded_packets();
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

// Every write the RX queue paired with the peer's TX queue `txq` has accepted is committed to L1. TX queue N reaches
// the peer's RX queue N (tt-isa-documentation BlackholeA0/EthernetTile/EthernetTxRx.md).
FORCE_INLINE bool rx_queue_committed(uint32_t txq) {
#ifdef ARCH_BLACKHOLE
    return eth_rxq_reg_read(txq, ETH_RXQ_OUTSTANDING_WR_CNT) == 0;
#else
    static_assert(!is_inter_domain_router, "the connect reads ETH_RXQ_OUTSTANDING_WR_CNT, defined for Blackhole only");
    return true;
#endif
}

// Waits until `done`, which is tested before `aborted`. False when `aborted` ends the wait.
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

// A flag word (InterDomainRouterControl::peer_flag): `echo` in bits 15..0, `own` in bits 31..16, each attempt number
// mapped into 1..65535, so a flag word is never 0. A stale flag is taken for current only if it is a multiple of 65535
// attempts old.
FORCE_INLINE uint32_t flag_word(uint32_t echo, uint32_t own) { return (echo % 65535 + 1) | ((own % 65535 + 1) << 16); }

// This end's flag, carrying the peer's attempt number `peer_attempt` and this end's `attempt`, on the receiver's
// queue, which carried every credit frame of its last session; then the peer's flag carrying the same two numbers the
// other way round, and every write the RX queue paired with the peer's receiver queue has accepted committed to L1, the
// peer's last credit frames among them. False when `aborted` ends the send or the wait. The receiver ERISC sends
// nothing during connect, so this is the receiver queue's only writer.
template <typename Aborted>
FORCE_INLINE bool exchange_flags(uint32_t peer_attempt, uint32_t attempt, Aborted aborted) {
    auto* c = inter_domain_control();
    // the flag's source is the marker's line; the marker send rewrites only marker[0]
    store_in_l1(c->marker[1], flag_word(peer_attempt, attempt));
    const uint32_t expected = flag_word(attempt, peer_attempt);
    const auto flag_landed = [c, expected] { return c->peer_flag == expected; };
    return ReceiverLinkTransport::send_with_context_switch(
               reinterpret_cast<uint32_t>(&c->marker[0]),
               reinterpret_cast<uint32_t>(&c->peer_flag_reserved),
               PACKET_WORD_SIZE_BYTES,
               aborted) &&
           wait_until(
               // the register is read only once the flag is seen; the word is read again after it reads 0, when every
               // unit the queue had accepted is in L1
               [flag_landed] { return flag_landed() && rx_queue_committed(receiver_txq_id) && flag_landed(); },
               aborted);
}

// The attempt at the CONNECT request `request` is given up when the host makes a newer request, or on termination.
FORCE_INLINE bool abandoned(uint32_t request) { return terminating() || inter_domain_request() != request; }

// The attempt's number, new for every attempt until relaunch; 0 once per 2^32 attempts (flag_word maps it into
// 1..65535).
FORCE_INLINE uint32_t attempt_number() {
    auto* c = inter_domain_control();
    return c->connects + c->connect_failures + 1;
}

// A connect attempt's first half, in state CONNECT, before the DRAINED sync: the peer parameters checked, the
// handshake, and the RX queue paired with the peer's sender queue quiet. Returns the peer's attempt number, or 0 when
// the attempt failed or was given up (abandoned) at any wait.
__attribute__((noinline, cold)) uint32_t meet_peer(uint32_t request) {
    using namespace erisc::datamover::handshake;
    auto* c = inter_domain_control();
    const auto aborted = [request] { return abandoned(request); };
    c->peer_flag = 0;
    // every VC sends into the peer's VC2 receiver channel, wherever its layout put it
    const uint32_t first = c->peer_vc2_receiver_addr;
    const uint32_t slots = c->peer_vc2_receiver_slots;
    if (c->peer_domain_id == c->local_domain_id || !PeerReceiverChannelProgress::encodable(first, slots) ||
        slots < most_slots_to_send || c->peer_max_packet_size_bytes != channel_buffer_size) {
        return 0;
    }
    PeerReceiverChannelProgress::set_peer(first, slots);
    const auto& rt = l1_routing_table();
    auto* info = reinterpret_cast<volatile tt_l1_ptr handshake_info_t*>(handshake_addr);
    // every handshake frame carries scratch[2] into the peer's padding[0]; the handshake leaves it alone
    store_in_l1(info->scratch[2], attempt_number());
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
    // a handshake given up as the peer's frame landed leaves MAGIC here and none at the peer
    if (info->local_value != MAGIC_HANDSHAKE_VALUE || aborted()) {
        return 0;
    }
    telemetry_block()->static_info.neighbor_mesh_id = info->neighbor_mesh_id;
    telemetry_block()->static_info.neighbor_device_id = info->neighbor_device_id;
    // the peer's earlier sender-queue writes, its marker among them, can commit after its handshake frame
    if (!wait_until([] { return rx_queue_committed(sender_txq_id); }, aborted)) {
        return 0;
    }
    return info->padding[0];
}

// A connect attempt's second half, after the DRAINED sync (the receiver ERISC's last drain pass counted what the peer
// sent before its handshake frame): the flags, given up (abandoned) until this end's flag is sent and after it only
// while the peer's flag has not landed. An older flag frame still being re-sent can carry this attempt's flag word
// before the send. `peer_attempt` 0: the first half failed. Ends in SERVICE_TRAFFIC (true) or
// DRAIN (false), with `request` finished.
__attribute__((noinline, cold)) bool connect(uint32_t request, uint32_t peer_attempt) {
    auto* c = inter_domain_control();
    const auto aborted = [request] { return abandoned(request); };
    c->peer_marker = 0;
    const bool connected = peer_attempt != 0 && !aborted() && exchange_flags(peer_attempt, attempt_number(), aborted);
    if (connected) {
        // the peer's last credit frames are in L1 (exchange_flags), and its next ones follow this end's packets
        zero_credit_counters(to_sender_remote_ack_counters_base_address);
        zero_credit_counters(to_sender_remote_completion_counters_base_address);
        c->connects++;
    } else {
        c->connect_failures++;
    }
    set_inter_domain_state(connected ? InterDomainState::SERVICE_TRAFFIC : InterDomainState::DRAIN);
    store_in_l1(c->command_ack, request);
    return connected;
}

FORCE_INLINE bool start_disconnect() {
    if (terminating()) {
        return false;
    }
    set_inter_domain_state(InterDomainState::DISCONNECT);
    return true;
}

// A pending FORCE_DISCONNECT request word, `request`.
FORCE_INLINE bool forced(uint32_t request) {
    return inter_domain_command_of(request) == InterDomainCommand::FORCE_DISCONNECT &&
           inter_domain_request_pending(request, inter_domain_control()->command_ack);
}

// DISCONNECT and WAIT_PEER_MARKER: the marker is sent when the request word read on entry is DISCONNECT, and the
// wait ends on the peer's marker, a pending FORCE_DISCONNECT or termination. Finishes the request word last read.
__attribute__((noinline, cold)) void exchange_markers() {
    auto* c = inter_domain_control();
    uint32_t request = inter_domain_request();
    if (inter_domain_command_of(request) == InterDomainCommand::DISCONNECT) {
        store_in_l1(c->marker[0], c->connects);
        SenderLinkTransport::send_with_context_switch(
            reinterpret_cast<uint32_t>(&c->marker[0]),
            reinterpret_cast<uint32_t>(&c->peer_marker),
            PACKET_WORD_SIZE_BYTES,
            [] { return terminating() || forced(inter_domain_request()); });
        set_inter_domain_state(InterDomainState::WAIT_PEER_MARKER);
        wait_until(
            [c] { return c->peer_marker != 0; },
            [&request] {
                request = inter_domain_request();
                return terminating() || forced(request);
            });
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
    });
}

}  // namespace fabric_router::sender

namespace fabric_router {

template <typename Loop>
FORCE_INLINE void run_inter_domain(const RuntimeArgs& args, Loop&& loop) {
    for (;;) {
        bool on = false;
        uint32_t request = 0;
        uint32_t peer_attempt = 0;
        if constexpr (is_teardown_master) {
            request = sender::drain();
            on = request != 0;  // state CONNECT; DRAIN on termination, where the receiver ERISC leaves too
            if (on) {
                peer_attempt = sender::meet_peer(request);
            }
        } else {
            receiver::drain();
        }
        if (!finish_step<Phase::DRAINED>(on, InterDomainState::CONNECT)) {
            break;
        }
        if constexpr (is_teardown_master) {
            on = sender::connect(request, peer_attempt);
        }
        if (!finish_step<Phase::PEER_CONNECTED>(on, InterDomainState::SERVICE_TRAFFIC)) {
            continue;
        }
        // the teardown master stored the finished CONNECT request (read back) before it raised PEER_CONNECTED
        served_request = inter_domain_control()->command_ack;
        loop();
        if constexpr (is_teardown_master) {
            on = sender::start_disconnect();
        }
        if (!finish_step<Phase::SERVICE_DONE>(on, InterDomainState::DISCONNECT)) {
            break;
        }
        init_context_switch_state();
        if constexpr (is_teardown_master) {
            sender::exchange_markers();
        }
        sync_erisc(Phase::MARKERS_EXCHANGED);
        if constexpr (is_receiver_role) {
            receiver::reset_link();
        }
        if constexpr (is_sender_role) {
            sender::reset_link(args);
        }
    }
}

}  // namespace fabric_router
