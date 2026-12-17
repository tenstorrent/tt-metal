// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
// mcast_pipe — `SenderPipe` / `ReceiverPipe`: a NoC-multicast + semaphore-handshake helper.
// =============================================================================
//
// Wraps the recurring dataflow block:
//
//   stage a source L1 region -> multicast a block to an exact receiver set ->
//   signal the receivers that the data is ready.
//
// Sender cores use `SenderPipe`; receiver cores use `ReceiverPipe`.
//
// Preconditions: one active sender per round; semaphores are initialized to INVALID on every
// participating core; the landing address `dst_l1` is identical across all receivers.
// =============================================================================

#pragma once

#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/pipes/pipe_common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_semaphore.hpp"

#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "hostdevcommon/common_values.hpp"

namespace dataflow_kernel_lib {

// One host-prepared rectangle consumed by a hardware-multicast sender pipe.
struct RectangleRuntimeArguments {
    NocBounds bounds;
    uint32_t remote_count;
    uint32_t loopback_count;
    SenderMcastMode sender_mcast_mode;
};

// Owning, capacity-sized pipe state, independent of the serialized runtime-argument layout.
template <uint32_t Capacity>
struct SenderRuntimeArgumentsFor {
    static_assert(Capacity >= 1 && Capacity <= MAX_MCAST_RECTANGLES, "Multicast supports one to three rectangles");
    RectangleRuntimeArguments rectangles[Capacity]{};
    uint32_t num_rectangles = 0;
    uint32_t ack_count = 0;
};

static_assert(sizeof(RectangleRuntimeArguments) == mcast_wire::RECT_WORDS * sizeof(uint32_t));

namespace detail {

// =============================================================================
// SenderPipe — the broadcasting face of the channel.
// =============================================================================
//   * NOC_ID                     — compile-time NoC id; must match the `noc` argument.
//   * DataReadyBinding          — sender-to-receiver data-ready semaphore id.
//   * PRE_HANDSHAKE              — wait for receiver readiness before sending data or a signal.
//   * ConsumerReadyBinding      — receiver-to-sender readiness semaphore id; required with PRE_HANDSHAKE.
//   * SignalSourceBinding       — local cell holding VALID, the source of outgoing rotating Flag signals.
//   * DATA_READY_SIGNAL          — Flag (default) or Counter.
//   * ROTATING_SENDER            — whether this core sends on some rounds and receives on others.
//   * SHARED_SIGNAL_SOURCE       — another channel on this RISC binds the same signal source.
// Semaphore arguments accept either legacy numeric IDs or native SemaphoreBindingToken values.
// An unused role accepts nullptr; no Semaphore is constructed for that role.
//
// A rotating Flag sender cannot multicast VALID from its data-ready cell: that cell also receives other
// senders' flags and is cleared between rounds, and the NoC may read a write source after the flush that
// wait_write_sources_read() observes. The sender instead relays VALID from SignalSourceBinding, which it
// initializes once and never changes. Values above VALID still use the data-ready cell as their source,
// with the source-read wait before it is cleared; the split covers only the ordinary VALID path.
template <
    uint8_t NOC_ID,
    typename DataReadyBinding,
    bool PRE_HANDSHAKE,
    typename ConsumerReadyBinding,
    typename SignalSourceBinding,
    DataReadySignal DATA_READY_SIGNAL = DataReadySignal::Flag,
    bool ROTATING_SENDER = false,
    SenderMcastMode SENDER_MCAST_MODE = SenderMcastMode::Unknown,
    uint32_t MAX_RECTS = 1,
    bool SHARED_SIGNAL_SOURCE = false>
class SenderPipeImpl {
    static_assert(MAX_RECTS >= 1 && MAX_RECTS <= MAX_MCAST_RECTANGLES, "Multicast supports one to three rectangles");
    static_assert(
        mcast_wire::concrete(SENDER_MCAST_MODE) || SENDER_MCAST_MODE == SenderMcastMode::Unknown,
        "SenderPipe requires a concrete sender multicast mode or Unknown");
    static_assert(
        !PRE_HANDSHAKE || detail::mcast_semaphore_id(ConsumerReadyBinding{}) != UNUSED_SEM_ID,
        "PRE_HANDSHAKE=true requires a real ConsumerReadyBinding (the receiver->sender readiness ack). "
        "Pass it, or set PRE_HANDSHAKE=false for a fire-and-forget broadcast.");
    static constexpr bool SPLIT_SIGNAL_SOURCE = ROTATING_SENDER && DATA_READY_SIGNAL == DataReadySignal::Flag;
    static_assert(
        !SPLIT_SIGNAL_SOURCE || detail::mcast_semaphore_id(SignalSourceBinding{}) != UNUSED_SEM_ID,
        "A rotating Flag sender requires a SignalSourceBinding distinct from its data-ready cell.");
    static_assert(
        !SPLIT_SIGNAL_SOURCE ||
            (detail::mcast_semaphore_id(SignalSourceBinding{}) != detail::mcast_semaphore_id(DataReadyBinding{}) &&
             detail::mcast_semaphore_id(SignalSourceBinding{}) != detail::mcast_semaphore_id(ConsumerReadyBinding{}) &&
             detail::mcast_semaphore_id(DataReadyBinding{}) != detail::mcast_semaphore_id(ConsumerReadyBinding{})),
        "Rotating Flag data-ready, consumer-ready and signal-source roles must use distinct semaphores.");

public:
    // Capture prepared values once. Argument storage may be changed or destroyed after construction.
    FORCE_INLINE explicit SenderPipeImpl(const Noc& noc, const SenderRuntimeArgumentsFor<MAX_RECTS>& runtime_args);

    // ===== DATA channel (a block + a ready signal) =====
    // send() handles receiver readiness when enabled, data multicast, ready signaling, and source L1 protection.
    // With SOURCE_GUARD=CallerManaged, the caller provides that protection, so send() may return before the NoC
    // finishes reading source L1. A Flag signal carries `value` (>= VALID) with the block, as send_signal() does.
    template <SourceL1Guard SOURCE_GUARD = SourceL1Guard::Guard>
    FORCE_INLINE void send(uint32_t src_l1, uint32_t dst_l1, uint32_t size, uint32_t value = VALID);

    // ===== CONTROL channel (a signal with no data block) =====
    // Handle receiver readiness when enabled, then broadcast a control signal.
    // Flag sends `value`; Counter records one event. Pairs with ReceiverPipe::receive_signal(round).
    // CallerManaged requires the caller to preserve the local Flag semaphore value until the NoC
    // has read it. Rotating Flag cleanup and Counter atomic completion remain protected in either policy.
    template <SourceL1Guard SOURCE_GUARD = SourceL1Guard::Guard>
    FORCE_INLINE void send_signal(uint32_t value = VALID);

private:
    template <SenderMcastMode RECTANGLE_MCAST_MODE>
    FORCE_INLINE void send_rectangle_(
        const RectangleRuntimeArguments& rectangle, uint32_t src_l1, uint32_t dst_l1, uint32_t size, uint32_t value);
    FORCE_INLINE void send_data_(
        const RectangleRuntimeArguments& rectangle,
        bool loopback,
        uint32_t src_l1,
        uint32_t dst_l1,
        uint32_t size,
        uint32_t mcast_dests);
    FORCE_INLINE void signal_ready_(
        const RectangleRuntimeArguments& rectangle, bool loopback, uint32_t mcast_dests, uint32_t value = VALID);
    // reused_flag_source: this round multicast from the data-ready cell, which settle_own_flag_() changes next.
    template <SourceL1Guard SOURCE_GUARD>
    FORCE_INLINE void fence_(bool loopback, bool reused_flag_source);
    // After a round: a rotating Flag sender clears a data-ready cell it wrote or received itself;
    // a fixed one holds `value` for its observers.
    FORCE_INLINE void settle_own_flag_(uint32_t value, bool self_delivered);
    FORCE_INLINE void local_copy_(uint32_t src_l1, uint32_t dst_l1, uint32_t size);

    Noc noc_;
    decltype(detail::make_mcast_semaphore<DataReadyBinding{}>()) data_ready_;
    decltype(detail::make_mcast_semaphore<ConsumerReadyBinding{}>()) consumer_ready_;
    decltype(detail::make_mcast_semaphore<SignalSourceBinding{}>()) signal_source_;
    SenderRuntimeArgumentsFor<MAX_RECTS> args_;
    // Sender membership selects the payload fence even when src == dst skips a local write.
    bool loopback_ = false;
    // A loopback multicast to a different dst_l1 also delivers the Flag to this core's data-ready cell.
    FORCE_INLINE bool include_source_() const {
        if constexpr (SENDER_MCAST_MODE == SenderMcastMode::Unknown) {
            return include_source_rectangle_;
        } else {
            return SENDER_MCAST_MODE == SenderMcastMode::MulticastIncludeSource;
        }
    }
    bool include_source_rectangle_ = false;
};

// =============================================================================
// ReceiverPipe — the listening face of the channel.
// =============================================================================
//   * DataReadyBinding      — sender-to-receiver data-ready semaphore id.
//   * PRE_HANDSHAKE          — signal receiver readiness before waiting; must match the SenderPipe's.
//   * ConsumerReadyBinding  — receiver-to-sender readiness semaphore id; required with PRE_HANDSHAKE.
//   * DATA_READY_SIGNAL      — must match the SenderPipe's.
//   * NUM_SENDERS            — number of stored sender coordinate pairs.
//   * SenderCoordinates      — indexable coordinate view, stored by value (a pointer by default).
//
// With PRE_HANDSHAKE=false, the kernel writer must ensure any prior accesses to
// the landing region finish before the sender can write it, e.g. through
// synchronization in an earlier operation phase. Without such ordering, leave
// the region untouched until receive() completes.
// receive() waits for completed delivery; calling it does not start the transfer.
//
template <
    typename DataReadyBinding,
    bool PRE_HANDSHAKE,
    typename ConsumerReadyBinding,
    DataReadySignal DATA_READY_SIGNAL = DataReadySignal::Flag,
    uint32_t NUM_SENDERS = 1,
    typename SenderCoordinates = const uint32_t*>
class ReceiverPipeImpl {
    static_assert(
        !PRE_HANDSHAKE || detail::mcast_semaphore_id(ConsumerReadyBinding{}) != UNUSED_SEM_ID,
        "PRE_HANDSHAKE=true requires a real ConsumerReadyBinding (the receiver->sender readiness ack). "
        "Pass it, or set PRE_HANDSHAKE=false to wait the data-ready signal without acking.");
    static_assert(NUM_SENDERS >= 1, "ReceiverPipe needs at least one sender coord pair.");

public:
    // Supplies NUM_SENDERS virtual NoC coordinate pairs; pointer-backed storage must outlive the pipe.
    template <typename CoordinateSource = SenderCoordinates>
    FORCE_INLINE explicit ReceiverPipeImpl(const Noc& noc, CoordinateSource sender_coords);

    // Handle receiver readiness, then wait for data from the sender selected by the absolute work round.
    FORCE_INLINE void receive(uint32_t round = 0);

    // Transport-compatible receive used by kernels that may also be configured for chain forwarding.
    // Hardware multicast lands the payload directly, so dst_l1 and size_bytes are intentionally ignored.
    template <SourceL1Guard = SourceL1Guard::Guard>
    FORCE_INLINE void receive_and_forward(uint32_t /*dst_l1*/, uint32_t /*size_bytes*/, uint32_t round = 0) {
        receive(round);
    }

    // Handle receiver readiness when enabled, then wait for a control signal.
    // Returns the Flag value or round + 1 for Counter. Pairs with SenderPipe::send_signal().
    FORCE_INLINE uint32_t receive_signal(uint32_t round = 0);

private:
    Noc noc_;
    decltype(detail::make_mcast_semaphore<DataReadyBinding{}>()) data_ready_;
    decltype(detail::make_mcast_semaphore<ConsumerReadyBinding{}>()) consumer_ready_;
    SenderCoordinates coords_;  // Stored by value; pointer views still require invocation-lived storage.
    // A fixed sender's coordinates, read once so each round's ack does not reload them from coords_.
    uint32_t fixed_sender_x_ = 0;
    uint32_t fixed_sender_y_ = 0;
};

}  // namespace detail

template <
    uint8_t NOC_ID,
    McastSemaphoreBinding DATA_READY_SEM_ID,
    bool PRE_HANDSHAKE = true,
    McastSemaphoreBinding CONSUMER_READY_SEM_ID = UNUSED_SEM_ID,
    DataReadySignal DATA_READY_SIGNAL = DataReadySignal::Flag,
    bool ROTATING_SENDER = false,
    SenderMcastMode SENDER_MCAST_MODE = SenderMcastMode::Unknown,
    uint32_t MAX_RECTS = 1,
    McastSemaphoreBinding SIGNAL_SOURCE_SEM_ID = UNUSED_SEM_ID>
using SenderPipe = detail::SenderPipeImpl<
    NOC_ID,
    detail::McastSemaphoreToken<DATA_READY_SEM_ID>,
    PRE_HANDSHAKE,
    detail::McastSemaphoreToken<CONSUMER_READY_SEM_ID>,
    detail::McastSemaphoreToken<SIGNAL_SOURCE_SEM_ID>,
    DATA_READY_SIGNAL,
    ROTATING_SENDER,
    SENDER_MCAST_MODE,
    MAX_RECTS>;

template <
    McastSemaphoreBinding DATA_READY_SEM_ID,
    bool PRE_HANDSHAKE = true,
    McastSemaphoreBinding CONSUMER_READY_SEM_ID = UNUSED_SEM_ID,
    DataReadySignal DATA_READY_SIGNAL = DataReadySignal::Flag,
    uint32_t NUM_SENDERS = 1,
    typename SenderCoordinates = const uint32_t*>
using ReceiverPipe = detail::ReceiverPipeImpl<
    detail::McastSemaphoreToken<DATA_READY_SEM_ID>,
    PRE_HANDSHAKE,
    detail::McastSemaphoreToken<CONSUMER_READY_SEM_ID>,
    DATA_READY_SIGNAL,
    NUM_SENDERS,
    SenderCoordinates>;

}  // namespace dataflow_kernel_lib

#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/pipes/mcast_pipe.inl"
