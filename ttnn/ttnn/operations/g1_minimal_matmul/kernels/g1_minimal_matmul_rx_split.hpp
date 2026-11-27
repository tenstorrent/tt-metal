// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// R1b rotating A stream: a multicast receiver whose readiness ACK and data WAIT are separate calls
// (tournament 2, perf_experiments/t2p2_act_stream_rounds).
//
// RAW justification (bypasses dataflow_kernel_lib ReceiverPipe::receive(round), mcast_pipe.inl): receive() fuses
// "ack round r's sender" with "wait for round r's data", so an injector could not ack round r + 1 and THEN spend
// ~3 us of RISC time issuing its next turn's A reads: either the issue sat in front of its own send (HEAD: issued
// before the send whenever the next turn's slots were free -- every first-cycle round) or in front of its ack of
// round r + 1 (which gates round r + 1's send). With the two halves apart the issue leaves the critical path, and a
// core polls the data-ready flag itself, so an injector issues its next turn's reads one tile per poll while it
// waits for the other injectors' rounds. The mechanism is the pipe's own: consumer_ready.up(sender of round r), then
// wait / clear the data-ready flag, from the same semaphore bindings and sender coordinate table the pipe uses
// (template-parameter extraction from McastArgs::ReceiverPipeType: nothing is duplicated host-side). The protocol is
// unchanged -- a core acks round r only after it consumed round r - 1's flag -- so this is a pure reordering of the
// RISC's work. Helper follow-up: ReceiverPipe::receive_ack(round) / ready(round) / receive_wait(round).

#include <cstdint>
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

namespace gm_rx {

template <typename T>
struct RxTraits;

template <
    typename DataReadyBinding,
    bool PRE_HANDSHAKE,
    typename ConsumerReadyBinding,
    dataflow_kernel_lib::DataReadySignal SIGNAL,
    uint32_t NUM_SENDERS,
    typename SenderCoordinates>
struct RxTraits<dataflow_kernel_lib::detail::ReceiverPipeImpl<
    DataReadyBinding,
    PRE_HANDSHAKE,
    ConsumerReadyBinding,
    SIGNAL,
    NUM_SENDERS,
    SenderCoordinates>> {
    using DataReady = DataReadyBinding;
    using ConsumerReady = ConsumerReadyBinding;
    using Coords = SenderCoordinates;
    static constexpr bool pre_handshake = PRE_HANDSHAKE;
    static constexpr dataflow_kernel_lib::DataReadySignal signal = SIGNAL;
    static constexpr uint32_t num_senders = NUM_SENDERS;
};

// Stand-in for writers without a rotating A stream (kernel_main is not a template: both faces must compile).
struct NoReceiver {
    FORCE_INLINE explicit NoReceiver(const Noc&) {}
    template <typename MC>
    FORCE_INLINE NoReceiver(const Noc&, const MC&) {}
    FORCE_INLINE void ack(uint32_t) {}
    FORCE_INLINE bool ready(uint32_t) const { return true; }
    FORCE_INLINE void wait(uint32_t) {}
};

// MC = the McastArgs type, RT_BASE its runtime-arg offset. receive(r) == ack(r); wait(r).
template <typename MC, uint32_t RT_BASE>
class SplitReceiver {
    using T = RxTraits<typename MC::ReceiverPipeType>;
    static_assert(T::pre_handshake, "the split ack needs the receiver handshake");
    static constexpr bool counter = T::signal == dataflow_kernel_lib::DataReadySignal::Counter;

public:
    FORCE_INLINE explicit SplitReceiver(const Noc& noc) :
        noc_(noc),
        data_ready_(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::DataReady{}>()),
        consumer_ready_(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()),
        coords_(dataflow_kernel_lib::detail::PositionalMcastRuntime<RT_BASE>::coordinates(
            MC::runtime_layout.sender_coordinates)) {}
    FORCE_INLINE SplitReceiver(const Noc& noc, const MC&) : SplitReceiver(noc) {}

    // "My slot for round r is free": increment round r's sender's consumer-ready counter. Call it only after
    // wait(r - 1) (Flag: the sender may set this core's flag as soon as every core acked).
    FORCE_INLINE void ack(uint32_t round) {
        const uint32_t s = round % T::num_senders;
        consumer_ready_.up(
            noc_,
            coords_
                [dataflow_kernel_lib::mcast_wire::SENDER_COORD_WORDS * s + dataflow_kernel_lib::mcast_wire::SENDER_X],
            coords_
                [dataflow_kernel_lib::mcast_wire::SENDER_COORD_WORDS * s + dataflow_kernel_lib::mcast_wire::SENDER_Y],
            1);
    }
    // Non-blocking: has round r's data landed?
    FORCE_INLINE bool ready(uint32_t round) const {
        if constexpr (counter) {
            return data_ready_.value() >= round + 1;
        } else {
            return data_ready_.value() == VALID;
        }
    }
    // Wait for round r's data and consume its signal.
    FORCE_INLINE void wait(uint32_t round) {
        if constexpr (counter) {
            data_ready_.wait_min(round + 1);
        } else {
            data_ready_.wait(VALID);
            data_ready_.set(INVALID);
        }
    }

private:
    Noc noc_;
    decltype(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::DataReady{}>()) data_ready_;
    decltype(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()) consumer_ready_;
    typename T::Coords coords_;
};

// One FIXED-sender channel of the per-injector channels (writer GM_ACT_CHANNELS): the same split ack / wait on the
// channel's own semaphores; the ack goes to the channel's one sender (McastArgs::sender_x / sender_y).
template <typename MC>
class FixedSplitReceiver {
    using T = RxTraits<typename MC::ReceiverPipeType>;
    static_assert(T::pre_handshake, "the split ack needs the receiver handshake");
    static_assert(T::num_senders == 1, "one fixed sender per channel");
    static_assert(T::signal == dataflow_kernel_lib::DataReadySignal::Flag, "per-channel flags");

public:
    FORCE_INLINE FixedSplitReceiver(const Noc& noc, const MC& mc) :
        noc_(noc),
        data_ready_(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::DataReady{}>()),
        consumer_ready_(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()),
        sx_(mc.sender_x()),
        sy_(mc.sender_y()) {}
    FORCE_INLINE void ack(uint32_t) { consumer_ready_.up(noc_, sx_, sy_, 1); }
    FORCE_INLINE bool ready(uint32_t) const { return data_ready_.value() == VALID; }
    FORCE_INLINE void wait(uint32_t) {
        data_ready_.wait(VALID);
        data_ready_.set(INVALID);
    }

private:
    Noc noc_;
    decltype(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::DataReady{}>()) data_ready_;
    decltype(dataflow_kernel_lib::detail::make_mcast_semaphore<typename T::ConsumerReady{}>()) consumer_ready_;
    uint32_t sx_, sy_;
};

// The rotating A stream's receiver: round r on channel r % CHANNELS (R0 alone, given absolute rounds, when
// CHANNELS == 1: the one rotating-sender channel; else each channel sees its own turn index r / CHANNELS).
template <typename R0, typename R1, typename R2, uint32_t CHANNELS>
class Rotating {
public:
    template <typename M0, typename M1, typename M2>
    FORCE_INLINE Rotating(const Noc& noc, const M0& m0, const M1& m1, const M2& m2) :
        r0_(noc, m0), r1_(noc, m1), r2_(noc, m2) {}
    FORCE_INLINE void ack(uint32_t r) {
        const uint32_t c = ch(r), t = turn(r);
        c == 0 ? r0_.ack(t) : c == 1 ? r1_.ack(t) : r2_.ack(t);
    }
    FORCE_INLINE bool ready(uint32_t r) const {
        const uint32_t c = ch(r), t = turn(r);
        return c == 0 ? r0_.ready(t) : c == 1 ? r1_.ready(t) : r2_.ready(t);
    }
    FORCE_INLINE void wait(uint32_t r) {
        const uint32_t c = ch(r), t = turn(r);
        c == 0 ? r0_.wait(t) : c == 1 ? r1_.wait(t) : r2_.wait(t);
    }

private:
    static constexpr uint32_t ch(uint32_t r) { return CHANNELS == 1 ? 0 : r % CHANNELS; }
    static constexpr uint32_t turn(uint32_t r) { return CHANNELS == 1 ? r : r / CHANNELS; }
    R0 r0_;
    R1 r1_;
    R2 r2_;
};

}  // namespace gm_rx
