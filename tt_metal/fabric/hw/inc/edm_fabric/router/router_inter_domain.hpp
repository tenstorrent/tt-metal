// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "router_init.hpp"
#include "router_receiver.hpp"
#include "router_sender.hpp"
#ifdef ARCH_BLACKHOLE
#include "internal/ethernet/eth_ptp.hpp"
#endif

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
        router_invalidate_l1_cache<ENABLE_RISC_CPU_DATA_CACHE>();
        outcome = inter_domain_control()->state == s;
        if constexpr (PHASE == EriscSyncPhase::DRAINED) {
            if (outcome) {
                ckernel::store_blocking(&inter_domain_control()->invalid_source_fault, 0u);
            }
        }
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
// A source drop is served here too, and an owner's receive relay: packets left in it would hold off the aux router's
// answer.
template <typename Connections>
FORCE_INLINE void drain(Connections& downstreams) {
    if constexpr (runs_receive_relay) {
        local_write_init();
    }
    bool requested;
    do {
        poll_source_drop(downstreams);
        if constexpr (runs_receive_relay) {
            step_receive_relay(downstreams);
        }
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

// The teardown master yields to routing after limit polls and restarts its local count.
FORCE_INLINE void run_routing_now_and_then(uint32_t& polls, uint32_t limit = POLLS_PER_ROUTING_RUN) {
    if (polls++ == limit) {
        polls = 0;
        fabric_run_routing();
    }
}

static_assert(
    !is_inter_domain_router || !is_teardown_master || is_sender_role,
    "the inter-domain life cycle's ERISC drains the sender channels");

// Sender channels share a circular buffer with their producer across sessions. Both ends must
// account for discarded slots to keep their positions and credits in sync. Returns the packets dropped.
__attribute__((noinline, cold)) uint32_t drop_held_packets(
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
        return 0;
    }
    increment_local_update_ptr_val(free_slots_stream, n);
    // 0: a worker channel, or no upstream router connected (a channel forced on by trimming)
    if (upstream_free_slots_addr != 0) {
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
    return n;
}

// Worker channel CH in DRAIN, on the state the next session starts from: its held packets dropped and credited, then
// its connection served, so a worker on this chip can open, send and close without stalling. The channel is not
// restarted: only the packets its free-slots register counts, as the service loop counts them, are consumed.
template <size_t CH>
__attribute__((noinline, cold)) void drop_worker_packets() {
    auto& state = persistent_worker_states.template get<CH>();
    const uint32_t n = drop_held_packets(
        SenderChannel<CH>::free_slots_stream,
        SenderChannel<CH>::num_slots,
        SenderChannel<CH>::first_slot_addr,
        SenderChannel<CH>::last_slot_addr,
        state.progress,
        0);
    if (n != 0) {
        state.credit_offset += n;
        const bool connected = WorkerChannel<CH>::connected(state);
        if (connected) {
            WorkerChannel<CH>::preset_credit();  // the base firmware may have used the command buffer
        }
        WorkerChannel<CH>::credit(state.credit_offset, connected);
    }
    WorkerChannel<CH>::check_connection(
        state, *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(WorkerChannel<CH>::connection_semaphore_addr));
}

// Producers need credits even in DRAIN so upstream routers and workers can finish outstanding sends.
FORCE_INLINE void drop_sender_packets() {
    for_each_index<NUM_SENDER_CHANNELS>([](auto i) {
        constexpr size_t CH = decltype(i)::value;
        if constexpr (((SenderChannels::forwarding_channels >> CH) & 1u) != 0) {
            drop_held_packets(
                SenderChannel<CH>::free_slots_stream,
                SenderChannel<CH>::num_slots,
                SenderChannel<CH>::first_slot_addr,
                SenderChannel<CH>::last_slot_addr,
                persistent_forwarding_states.template get<CH>().progress,
                ForwardingChannel<CH>::upstream_free_slots_addr());
        } else if constexpr (is_inter_domain_router && ((SenderChannels::worker_channels >> CH) & 1u) != 0) {
            drop_worker_packets<CH>();
        }
    });
}

// Publishes DRAIN and waits for a numbered CONNECT, acknowledging other requests without leaving DRAIN.
// Returns zero at termination.
FORCE_INLINE uint32_t drain() {
    auto* c = inter_domain_control();
    set_inter_domain_state(InterDomainState::DRAIN);
    uint32_t polls = 0;
    while (!terminating()) {
        // Read before the pass, so a packet that reached a channel before a CONNECT was written is dropped by the pass
        // that follows the read and cannot be sent in the session the CONNECT starts.
        const uint32_t request = inter_domain_request();
        drop_sender_packets();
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
    const bool committed = eth_rxq_reg_read(txq, ETH_RXQ_OUTSTANDING_WR_CNT) == 0;
    router_invalidate_l1_cache<ENABLE_RISC_CPU_DATA_CACHE>();
    return committed;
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

// Send once and wait for this queue's matching ID and committed writes. A peer can send before the local
// CONNECT, so leave the received word intact. Replacing the request or terminating cancels either wait.
template <typename Transport>
FORCE_INLINE bool exchange_connection_id(
    uint32_t request,
    uint32_t connection_id,
    volatile tt_l1_ptr uint32_t* destination,
    volatile tt_l1_ptr uint32_t* received) {
    const auto aborted = [request] { return terminating() || inter_domain_request() != request; };
    if (aborted() || !Transport::send_with_context_switch(
                         reinterpret_cast<uint32_t>(&inter_domain_control()->marker[0]),
                         reinterpret_cast<uint32_t>(destination),
                         PACKET_WORD_SIZE_BYTES,
                         aborted)) {
        return false;
    }
    const auto committed = [] { return rx_queue_committed(Transport::txq_id); };
    return wait_until([=] { return inter_domain_connection_id_landed(received, connection_id, committed); }, aborted);
}

// The receiver keeps draining until the sender queue handshake completes. Returns false if the connection ID or
// peer layout is invalid, the request is replaced, or the router terminates.
__attribute__((noinline, cold)) bool meet_peer(uint32_t request, uint32_t connection_id) {
    auto* c = inter_domain_control();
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
        ckernel::store_blocking(&c->marker[0], 0u);
        ckernel::store_blocking(&c->marker[1], connection_id);
        ckernel::store_blocking(&c->marker[2], static_cast<uint32_t>(rt.my_mesh_id));
        ckernel::store_blocking(&c->marker[3], static_cast<uint32_t>(rt.my_device_id));
        const bool peer_ready = exchange_connection_id<SenderLinkTransport>(
            request, connection_id, &c->peer_marker, &c->peer_connection_id);
        if (peer_ready) {
            telemetry_block()->static_info.neighbor_mesh_id = c->peer_mesh_id;
            telemetry_block()->static_info.neighbor_device_id = c->peer_device_id;
        }
        return peer_ready;
    }
    return false;
}

// Completes the credit exchange for a nonzero ID after the sender handshake, or records a failed CONNECT for
// zero. Acknowledges the request on either outcome. The hosts coordinate the two local outcomes.
__attribute__((noinline, cold)) bool connect(uint32_t request, uint32_t connection_id) {
    auto* c = inter_domain_control();
    const bool connected = connection_id != 0 && exchange_connection_id<ReceiverLinkTransport>(
                                                     request, connection_id, &c->peer_flag_reserved, &c->peer_flag);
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

// The low word of the PTP timer's count of the refclk, a fixed 50 MHz (eth_ptp.hpp). The wall clock counts AICLK
// cycles, whose rate DVFS changes.
#ifdef ARCH_BLACKHOLE
FORCE_INLINE uint32_t refclk_ticks() { return eth_ptp::kRefclkLo.read(); }
constexpr uint32_t refclk_ticks_per_ms = eth_ptp::kRefclkHz / 1000;
#else
static_assert(!is_inter_domain_router, "the marker wait reads the Blackhole PTP timer's refclk count");
FORCE_INLINE uint32_t refclk_ticks() { return 0; }
constexpr uint32_t refclk_ticks_per_ms = 0;
#endif

// A limit of `ms` milliseconds from construction; zero sets none. Each check adds the refclk's advance since the last,
// so the 32-bit count may wrap (every 85.9 s) between checks.
struct MarkerTimeout {
    uint64_t limit;
    uint64_t elapsed = 0;
    uint32_t last = refclk_ticks();
    explicit MarkerTimeout(uint32_t ms) : limit(uint64_t{ms} * refclk_ticks_per_ms) {}
    bool expired() {
        const uint32_t now = refclk_ticks();
        elapsed += now - last;
        last = now;
        return limit != 0 && elapsed >= limit;
    }
};

// An invalid source skips both markers and enters NOTIFY_HOST directly.
// A graceful disconnect sends a marker and waits for the peer's. A pending FORCE_DISCONNECT or termination
// interrupts both waits. Only the teardown master acknowledges the resulting request.
// disconnect_timeout_ms bounds the marker's send and the wait for the peer's; each new DISCONNECT restarts it. Past
// it the router stays in NOTIFY_HOST, finishing every request without acting, until FORCE_DISCONNECT or termination.
// connection_id is the active session's nonzero marker payload.
__attribute__((noinline, cold)) void exchange_markers(uint32_t connection_id) {
    auto* c = inter_domain_control();
    uint32_t request = inter_domain_request();
    bool notify_host = c->invalid_source_fault != 0;
    if (!notify_host && inter_domain_command_of(request) == InterDomainCommand::DISCONNECT) {
        MarkerTimeout timeout(c->disconnect_timeout_ms);
        const auto abort_marker_exchange = [c, &request, &timeout] {
            const uint32_t latest_request = inter_domain_request();
            if (latest_request != request &&
                inter_domain_command_of(latest_request) == InterDomainCommand::DISCONNECT) {
                timeout = MarkerTimeout(c->disconnect_timeout_ms);
            }
            request = latest_request;
            return terminating() || forced(request) || timeout.expired();
        };
        ckernel::store_blocking(&c->marker[0], connection_id);
        const bool sent = SenderLinkTransport::send_with_context_switch(
            reinterpret_cast<uint32_t>(&c->marker[0]),
            reinterpret_cast<uint32_t>(&c->peer_marker),
            PACKET_WORD_SIZE_BYTES,
            abort_marker_exchange);
        set_inter_domain_state(InterDomainState::WAIT_PEER_MARKER);
        // The peer's marker counts only when the router sees it before the timeout has expired.
        notify_host =
            !sent ||
            !wait_until([c, connection_id] { return c->peer_marker == connection_id; }, abort_marker_exchange) ||
            timeout.expired();
    }
    if (notify_host && !terminating() && !forced(request)) {
        set_inter_domain_state(InterDomainState::NOTIFY_HOST);
        uint32_t polls = 0;
        while (!terminating() && !forced(request)) {
            c->command_ack = request;
            request = inter_domain_request();
            run_routing_now_and_then(polls);
        }
    }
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

// Worker channel CH's slots its last session sent and did not credit back, credited to the worker (the read counter,
// and the worker's L1 while one is connected); its session counts restarted. Its connection, its producer cursor, its
// free-slots register and its next slot are left as they are, so a worker connected across the reset keeps sending.
template <size_t CH>
__attribute__((noinline, cold)) void return_worker_slots() {
    auto& state = persistent_worker_states.template get<CH>();
    auto& progress = state.progress;
    const uint32_t returned = SenderChannel<CH>::first_level_ack ? progress.first_level_acked : progress.completed;
    state.credit_offset += progress.sent;
    if (progress.sent != returned) {
        const bool connected = WorkerChannel<CH>::connected(state);
        if (connected) {
            WorkerChannel<CH>::preset_credit();  // the base firmware may have used the command buffer
        }
        WorkerChannel<CH>::credit(state.credit_offset, connected);
    }
    progress.sent = progress.completed = progress.first_level_acked = 0;
    progress.pieces_completed = {};
}

// The link's end for the sender channels: the peer-fed counters zeroed, and every channel's slots sent and not
// credited back returned to its producer, its session counts restarted. Writes nothing a producer writes.
__attribute__((noinline, cold)) void reset_link() {
    zero_credit_counters(to_sender_remote_ack_counters_base_address);
    zero_credit_counters(to_sender_remote_completion_counters_base_address);
    for_each_index<NUM_SENDER_CHANNELS>([](auto i) {
        constexpr size_t CH = decltype(i)::value;
        if constexpr (((SenderChannels::forwarding_channels >> CH) & 1u) != 0) {
            auto& state = persistent_forwarding_states.template get<CH>();
            return_forwarding_slots(state.progress, state.upstream_free_slots_addr, SenderChannel<CH>::first_level_ack);
        } else if constexpr (is_inter_domain_router && ((SenderChannels::worker_channels >> CH) & 1u) != 0) {
            return_worker_slots<CH>();
        }
        if constexpr (is_sender_channel_serviced[CH]) {
            split_send::clear(split_send::ledger_of<CH>());
        }
    });
}

}  // namespace fabric_router::sender

namespace fabric_router {

template <typename Connections, typename Loop>
FORCE_INLINE void run_inter_domain(Connections& downstreams, Loop&& loop) {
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
            receiver::drain(downstreams);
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
            sender::reset_link();
        }
    }
}

}  // namespace fabric_router
