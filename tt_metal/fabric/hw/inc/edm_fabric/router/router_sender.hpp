// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The sender program: sends packets from this router's sender channels over the Ethernet link into the remote router's
// receiver channel of the same VC, and credits each slot to its producer once the remote receiver completes it (or, on
// first-level-ack VCs, acks it).
//
// A pass: the first reads (the worker channels' connection semaphores and the free-slots registers of every VC with a
// worker channel, together; a VC without one reads its registers right before its visit, so a packet landing during the
// earlier visits does not wait a pass); each worker channel's connection (checked every pass, by rule; a change out of
// line); then one visit per VC against its remote receiver channel's progress: its worker channel, then its forwarding
// channels (skipped with one test when none has work). A channel with work sends, takes completions (and acks) and
// credits its producer. The loop-local VC is visited every pass; a later VC is skipped with one test when none of its
// channels has work. The pass makes no call while it sends and takes no closures (a lambda capturing the loop's state
// can keep that state in memory), so helpers recurse over channel masks.
//
// Each sender channel (SenderChannel<CH>) belongs to one VC (SenderVc<VC>); a VC's channels are worker channels
// (WorkerChannel<CH>; its first is its main worker channel) and forwarding channels (ForwardingChannel<CH>). Where
// state lives: SenderChannelStates.

#include <algorithm>
#include <type_traits>

#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_erisc_datamover_channels.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_router_flow_control.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/router_data_cache.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_utils.h"

#include "router_common.hpp"
#include "router_inter_domain_peer.hpp"
#include "router_round.hpp"
#include "router_telemetry.hpp"

namespace fabric_router::relay {
struct Target;  // router_inter_domain_relay.hpp
}  // namespace fabric_router::relay

namespace fabric_router::sender {

// A splitting router's relay connection (is_inter_domain_split), set at init.
inline relay::Target* split_target = nullptr;
// Packets split off so far (a round that splits is not idle: total_sent).
inline uint32_t split_count = 0;

// Deadlock-free Two-Tier anti-starvation for PackedChannels on torus/ring (enable_deadlock_avoidance):
// - Tier 1: straight-through CH_thru (non-injection) blocked K_STARVE_THRU times pauses all injection channels until
//   CH_thru sends (ring drains monotonically -> deadlock-free).
// - Tier 2: an injection channel blocked K_STARVE_INJ times pauses other injection channels (never CH_thru) until it
//   sends (bounds 8 KB injection wait against small-packet streams -> deadlock-free).
// Unreferenced on FIXED_SLOT and 2D mesh (stripped to 0 B .bss / 0 insns by LTO).
struct PackedTorusReservation {
    static constexpr uint8_t K_STARVE_THRU = 4;
    static constexpr uint8_t K_STARVE_INJ = 8;
    static constexpr uint8_t NONE = 0xFFu;

    uint8_t thru_blocked = 0;
    uint8_t inj_blocked = 0;
    uint8_t reserved_inj = NONE;
    bool reserve_thru = false;

    template <bool IS_INJECTION, size_t CH>
    FORCE_INLINE bool paused() const {
        if constexpr (!IS_INJECTION) {
            return false;
        } else {
            return reserve_thru || (reserved_inj != NONE && reserved_inj != static_cast<uint8_t>(CH));
        }
    }

    template <bool IS_INJECTION, size_t CH>
    FORCE_INLINE void note_blocked() {
        if constexpr (!IS_INJECTION) {
            if (!reserve_thru && ++thru_blocked >= K_STARVE_THRU) {
                reserve_thru = true;
            }
        } else {
            if (reserved_inj == NONE && !reserve_thru && ++inj_blocked >= K_STARVE_INJ) {
                reserved_inj = static_cast<uint8_t>(CH);
            }
        }
    }

    template <bool IS_INJECTION, size_t CH>
    FORCE_INLINE void note_sent() {
        if constexpr (!IS_INJECTION) {
            if (thru_blocked != 0) {
                thru_blocked = 0;
                reserve_thru = false;
            }
        } else {
            if (reserved_inj == static_cast<uint8_t>(CH)) {
                reserved_inj = NONE;
                inj_blocked = 0;
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Channels and their features
// ---------------------------------------------------------------------------------------------------------------------

// Sender channel CH: its slots, registers and counters, and its features (the host's, per channel or per VC).
template <size_t CH>
struct SenderChannel {
    static constexpr size_t vc = vc_of_sender_channel(CH);  // the host's layout (ct args)
    static constexpr bool is_packed = ChannelBufferTraits<vc>::is_packed;
    // A worker channel takes a worker on this chip (the host's role, SENDER_CH_<i>_IS_WORKER_CHANNEL); the others are
    // forwarding channels, which the routers on this chip facing other directions write into.
    static constexpr bool worker = is_sender_channel_worker[CH];
    static constexpr uint32_t num_slots = SENDER_NUM_BUFFERS_ARRAY[CH];
    static constexpr uint32_t first_slot_addr = channel_allocs::Entry<SENDER_TO_ENTRY_IDX[CH]>::base_address;
    static constexpr uint32_t last_slot_addr =
        is_packed ? (first_slot_addr + (num_slots << 7))
                  : ChannelBufferTraits<vc, false>::last_slot_addr(first_slot_addr, num_slots);
    static constexpr uint32_t logical_span_bytes = num_slots << 7;
    static constexpr uint32_t logical_end_addr = first_slot_addr + logical_span_bytes;
    // Its free-slots register: the host's table is by fabric position, the same on every router.
    static constexpr uint32_t free_slots_stream = sender_free_slots_streams[fabric_position_for_compact_sender(CH)];
    // Counters the remote receiver writes over the link.
    static constexpr uint32_t completion_counter_addr =
        sender_channel_counter_addr(to_sender_remote_completion_counters_base_address, CH);
    static constexpr uint32_t first_level_ack_counter_addr =
        sender_channel_counter_addr(to_sender_remote_ack_counters_base_address, CH);
    static constexpr bool first_level_ack = is_vc_first_level_ack_enabled[vc];
    // Bubble flow control: on a deadlock-avoiding ring or torus an injection channel (the worker channel; on a torus a
    // channel fed from the other axis, a turn) sends only with the host's count of free remote slots, at least two
    // (BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS[vc]); any other channel with one. (The
    // untrimmed array: GCC rejects the trimmed one's operator[] in this constant expression.)
    static constexpr bool bubble_flow_control_injection =
        enable_deadlock_avoidance && sender_channel_is_traffic_injection_channel_all_[CH];
    static constexpr uint32_t remote_free_slots_to_send =
        bubble_flow_control_injection ? BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS[vc] : 1;
    // The NoC of its producer's credits and connection handshake (the library's, from SENDER_CH_<i>_ACK_NOC_ID).
    static constexpr uint8_t producer_noc = tt::tt_fabric::worker_handshake_noc;

    // Whether its free-slots register (raw) says it holds a packet: the producer takes a slot per packet it writes, the
    // router gives one back per packet it sends, so anything but the initial value means a packet. ("Below the slot
    // count" would not do: an over-fill must read as holding packets, as the generic loop reads it, or it is never
    // served.)
    static FORCE_INLINE bool holds_packet(uint32_t free_slots_register) {
        if constexpr (is_packed) {
            return (free_slots_register & stream_count_mask) != ChannelBufferTraits<vc>::doorbell_init;
        } else {
            return (free_slots_register & stream_count_mask) != num_slots;
        }
    }

    static_assert(num_slots > 0 && num_slots <= stream_count_mask);
    static_assert(sender_channel_uses_counter_credits(CH), "the sender reads its credits from L1 counters");
};

// VC's sender features, from its channels' (each channel's VC and role are the host's): its serviced sender channels,
// its worker channel and its forwarding channels, and where its free-slots registers are read.
template <size_t VC>
struct SenderVc {
private:
    // The host's worker-role positions among VC's channels, serviced or not, one bit each.
    static constexpr uint32_t worker_positions = [] {
        uint32_t mask = 0;
        for (size_t ch = 0; ch < NUM_SENDER_CHANNELS; ch++) {
            mask |= (vc_of_sender_channel(ch) == VC && is_sender_channel_worker[ch]) ? 1u << ch : 0u;
        }
        return mask;
    }();

public:
    // VC's serviced sender channels, one bit each: its worker channel (where serviced) and its forwarding channels.
    static constexpr uint32_t sender_channels = [] {
        uint32_t mask = 0;
        for (size_t ch = 0; ch < NUM_SENDER_CHANNELS; ch++) {
            mask |= (vc_of_sender_channel(ch) == VC && is_sender_channel_serviced[ch]) ? 1u << ch : 0u;
        }
        return mask;
    }();
    static constexpr uint32_t worker_channels = sender_channels & worker_positions;
    static constexpr uint32_t forwarding_channels = sender_channels & ~worker_channels;
    // VC's worker channel, where this router serves one (named only under has_worker_channel).
    static constexpr bool has_worker_channel = worker_channels != 0;
    static constexpr size_t worker_channel = has_worker_channel ? lowest_bit(worker_channels) : 0;
    static constexpr uint32_t other_worker_channels = has_worker_channel ? without_lowest_bit(worker_channels) : 0u;
    // Where its free-slots registers are read: in the pass's first reads where VC has a worker channel (with its
    // connection semaphore, which those reads take anyway), otherwise right before VC's visits.
    static constexpr bool reads_free_slots_at_pass_start = has_worker_channel;
};

// The router's serviced sender channels, every VC's together, one bit per channel: all of them, by kind, and those
// whose free-slots registers the pass's first reads take; and the VCs they belong to, one bit per VC.
struct SenderChannels {
    static_assert(MAX_NUM_VCS == 3, "the sender's features and its pass name VCs 0, 1 and 2");
    static constexpr uint32_t serviced =
        SenderVc<0>::sender_channels | SenderVc<1>::sender_channels | SenderVc<2>::sender_channels;
    static constexpr uint32_t worker_channels =
        SenderVc<0>::worker_channels | SenderVc<1>::worker_channels | SenderVc<2>::worker_channels;
    static constexpr uint32_t other_worker_channels =
        SenderVc<0>::other_worker_channels | SenderVc<1>::other_worker_channels | SenderVc<2>::other_worker_channels;
    static constexpr uint32_t forwarding_channels = serviced & ~worker_channels;
    static constexpr uint32_t read_at_pass_start =
        (SenderVc<0>::reads_free_slots_at_pass_start ? SenderVc<0>::sender_channels : 0u) |
        (SenderVc<1>::reads_free_slots_at_pass_start ? SenderVc<1>::sender_channels : 0u) |
        (SenderVc<2>::reads_free_slots_at_pass_start ? SenderVc<2>::sender_channels : 0u);
    static constexpr uint32_t serviced_vcs = (SenderVc<0>::sender_channels != 0 ? 1u : 0u) |
                                             (SenderVc<1>::sender_channels != 0 ? 2u : 0u) |
                                             (SenderVc<2>::sender_channels != 0 ? 4u : 0u);

    // In Tensix mux mode the mux is the only producer: no router forwards into this one. (Channel trimming may leave
    // the mux's worker channel unserviced too.)
    static_assert(!tensix_mux_mode || forwarding_channels == 0);
    // A channel the host has wait for a static connection from an upstream router
    // (SENDER_CH_<i>_WAIT_STATIC_CONNECTION) is a forwarding channel.
    static_assert(
        [] {
            for (size_t ch = 0; ch < NUM_SENDER_CHANNELS; ch++) {
                if (is_sender_channel_serviced[ch] && sender_ch_wait_static_connection[ch] &&
                    ((forwarding_channels >> ch) & 1u) == 0) {
                    return false;
                }
            }
            return true;
        }(),
        "a static upstream connection is a forwarding channel's");
};

// The remote router's receiver channel of VC: its slots and its packets-received register.
template <size_t VC>
struct RemoteReceiverChannel {
    static constexpr bool is_packed = ChannelBufferTraits<VC>::is_packed;
    static constexpr size_t rx = receiver_channel_by_vc[is_inter_domain_router ? 2 : VC];
    static constexpr uint32_t num_slots = REMOTE_RECEIVER_NUM_BUFFERS_ARRAY[rx];
    static constexpr uint32_t first_slot_addr =
        eth_remote_channel_allocs::Entry<REMOTE_RECEIVER_TO_ENTRY_IDX[rx]>::base_address;
    static constexpr uint32_t last_slot_addr =
        is_packed ? (first_slot_addr + (num_slots << 7))
                  : ChannelBufferTraits<VC, false>::last_slot_addr(first_slot_addr, num_slots);
    static constexpr uint32_t logical_span_bytes = num_slots << 7;
    static constexpr uint32_t logical_end_addr = first_slot_addr + logical_span_bytes;
    static constexpr uint32_t packets_received_stream = to_receiver_packets_sent_streams[rx];
};

// ---------------------------------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------------------------------

// This router's progress into VC's remote receiver channel, in one word: the slots known free there (low 16 bits) and
// the next slot to fill, its address / 16 (high 16 bits). One word, so a VC kept in memory takes and puts back its
// progress with one load and one store. For ERISC L1 only (the remote receiver channel is always in the remote router's
// L1); a Tensix downstream must not reuse it.
template <size_t VC>
class RemoteReceiverChannelProgress {
public:
    // Every slot free; the next slot is the first.
    static constexpr RemoteReceiverChannelProgress start() {
        return RemoteReceiverChannelProgress(
            encode(RemoteReceiverChannel<VC>::num_slots, RemoteReceiverChannel<VC>::first_slot_addr));
    }

    FORCE_INLINE bool has_room(uint32_t n) const { return free_slots() >= n; }

    // The next slot's address: the high half in bytes, word >> ADDR_SHIFT (the free-slot count stays below
    // 1 << ADDR_SHIFT, so it shifts out).
    FORCE_INLINE uint32_t next_slot_addr() const { return word >> ADDR_SHIFT; }

    // After a send into the next slot: the next slot advances (wrapping modulo the ring span) and `units` free units
    // (1 slot for FIXED_SLOT, q quanta for PACKED) are taken.
    FORCE_INLINE void take_slot(uint32_t units = 1u) {
        if constexpr (ChannelBufferTraits<VC>::is_packed) {
            ASSERT(has_room(units));
            word += (units << (ADDR_SHIFT + ChannelBufferTraits<VC, true>::log2_quantum)) - units;
            if (__builtin_expect(word >= logical_end_word, 0)) {
                word -= logical_span_word;
            }
        } else {
            ASSERT(has_room(1));
            word += word >= last_slot_word ? wrap_add : advance_add;
        }
    }

    // Units (slots or quanta) the remote receiver completed: free again.
    FORCE_INLINE void add_free_slots(uint32_t n) {
        ASSERT(free_slots() + n <= RemoteReceiverChannel<VC>::num_slots);
        word += n;
    }

    FORCE_INLINE bool operator!=(const RemoteReceiverChannelProgress& other) const { return word != other.word; }

private:
    // The word: the free-unit count in the low FREE_SLOTS_BITS, the next address in 16 B units above it.
    static constexpr uint32_t FREE_SLOTS_BITS = 16;
    static constexpr uint32_t SLOT_ADDR_UNIT_BITS = 4;
    static constexpr uint32_t ADDR_SHIFT = FREE_SLOTS_BITS - SLOT_ADDR_UNIT_BITS;
    static constexpr uint32_t encode(uint32_t free_slots, uint32_t slot_addr) {
        return (slot_addr >> SLOT_ADDR_UNIT_BITS) << FREE_SLOTS_BITS | free_slots;
    }
    static constexpr uint32_t last_slot_word = encode(0, RemoteReceiverChannel<VC>::last_slot_addr);
    static constexpr uint32_t advance_add = encode(0, ChannelBufferTraits<VC>::stride_bytes) - 1;
    static constexpr uint32_t wrap_add =
        encode(0, RemoteReceiverChannel<VC>::first_slot_addr) - last_slot_word - 1;  // mod 2^32
    static constexpr uint32_t logical_end_word = encode(0, RemoteReceiverChannel<VC>::logical_end_addr);
    static constexpr uint32_t logical_span_word = encode(0, RemoteReceiverChannel<VC>::logical_span_bytes);
    static constexpr uint32_t SLOT_ADDR_UNIT_MASK = (1u << SLOT_ADDR_UNIT_BITS) - 1;
    static_assert(
        (RemoteReceiverChannel<VC>::first_slot_addr & SLOT_ADDR_UNIT_MASK) == 0 &&
        (ChannelBufferTraits<VC>::stride_bytes & SLOT_ADDR_UNIT_MASK) == 0);
    static_assert(
        (RemoteReceiverChannel<VC>::last_slot_addr >> SLOT_ADDR_UNIT_BITS) < (1u << (32 - FREE_SLOTS_BITS)),
        "a slot address fits in the high half");
    static_assert(
        !ChannelBufferTraits<VC>::is_packed ||
            ((RemoteReceiverChannel<VC>::logical_end_addr +
              ChannelBufferTraits<VC, true>::q_max * ChannelBufferTraits<VC, true>::quantum_bytes) >>
             SLOT_ADDR_UNIT_BITS) < (1u << (32 - FREE_SLOTS_BITS)),
        "packed overhang address fits in the high half without wrapping uint32_t");
    static_assert(
        RemoteReceiverChannel<VC>::num_slots < (1u << ADDR_SHIFT), "the free-slot count stays below 1 << ADDR_SHIFT");

    constexpr explicit RemoteReceiverChannelProgress(uint32_t w) : word(w) {}
    FORCE_INLINE uint32_t free_slots() const { return word & ((1u << FREE_SLOTS_BITS) - 1); }

    uint32_t word;
};

// The remote receiver progress VC's channels send against: on an inter-domain router every VC sends into the peer's one
// VC2 receiver channel, so every VC takes VC0's.
template <size_t VC>
constexpr size_t remote_progress_vc = is_inter_domain_router ? 0 : VC;
template <size_t VC>
using RemoteProgress = std::conditional_t<
    is_inter_domain_router,
    PeerReceiverChannelProgress,
    RemoteReceiverChannelProgress<remote_progress_vc<VC>>>;

// A sender channel's progress through its slots: its per-packet state.
struct SenderChannelProgress {
    uint32_t next_slot_addr;     // the next slot to send from
    uint32_t sent;               // packets sent
    uint32_t completed;          // completions taken
    uint32_t first_level_acked;  // first-level acks taken (first-level-ack VCs only)
};

// Zero-overhang Wrap-to-0 state per packed sender channel (in SenderChannelState, Local Data RAM; 0 B on FIXED_SLOT).
// By the 1-pending-wrap theorem (producer invariant wr_total - rd_total <= N_q), at most one uncredited wrap can ever
// be in flight per sender channel at any instant.
struct PackedSenderWrapState {
    uint32_t wrap_at_data_q = 0;
    uint32_t total_wrap_waste = 0;
    uint16_t wrap_waste_q = 0;
};

FORCE_INLINE uint32_t release_pending_wrap(PackedSenderWrapState& wrap, uint32_t returned_data) {
    if (__builtin_expect(wrap.wrap_waste_q != 0, 0) &&
        static_cast<int32_t>(returned_data - wrap.wrap_at_data_q) >= 0) {
        const uint32_t w = wrap.wrap_waste_q;
        wrap.wrap_waste_q = 0;
        wrap.total_wrap_waste += w;
        return w;
    }
    return 0;
}

// A sender channel's state: its progress, and its producer's link: a worker channel's connection state (the value its
// connection semaphore holds while nothing changes), a forwarding channel's upstream router's free-slots register
// address (cached when the upstream router connected).
template <size_t CH>
struct SenderChannelState {
    SenderChannelProgress progress = {SenderChannel<CH>::first_slot_addr, 0, 0, 0};
    [[no_unique_address]] Present<SenderChannel<CH>::worker, uint32_t, 0> connection_state =
        present<SenderChannel<CH>::worker, 0>(tt::tt_fabric::connection_interface::unused_connection_value);
    [[no_unique_address]] Present<!SenderChannel<CH>::worker, uint64_t, 1> upstream_free_slots_addr{};
    // packets split off to the aux router (is_inter_domain_split): credited when they leave, apart from completions
    [[no_unique_address]] Present<is_inter_domain_split, uint32_t, 3> split{};
    [[no_unique_address]] Present<SenderChannel<CH>::is_packed, PackedSenderWrapState, 4> wrap{};
};

// Cumulative wrap waste credited to CH's producer so far (0 on FIXED_SLOT).
template <size_t CH>
FORCE_INLINE uint32_t wrap_waste_of(const SenderChannelState<CH>& state) {
    if constexpr (SenderChannel<CH>::is_packed) {
        return state.wrap.total_wrap_waste;
    } else {
        return 0;
    }
}

// Slots credited for split packets so far (0 where nothing splits).
template <size_t CH>
FORCE_INLINE uint32_t split_of(const SenderChannelState<CH>& state) {
    if constexpr (is_inter_domain_split) {
        return state.split;
    } else {
        return 0;
    }
}

// VC's send state: its remote receiver channel's progress, and its worker channel's state where the VC has a serviced
// worker channel. (Its forwarding channels' states are SenderChannelStates::forwarding.)
template <size_t VC>
struct SenderVcState {
    RemoteProgress<VC> remote = RemoteProgress<VC>::start();
    [[no_unique_address]] Present<SenderVc<VC>::has_worker_channel, SenderChannelState<SenderVc<VC>::worker_channel>, 2>
        worker{};
};

// ---------------------------------------------------------------------------------------------------------------------
// Producers
// ---------------------------------------------------------------------------------------------------------------------

// Every sender channel position's library interface: its producer's connection (connection info, connection semaphore,
// the producer's credit address, cached when it connects). At a fixed location, not in run()'s frame: the out-of-line
// connection path reaches them by channel. Storage and an explicit start: the kernel runs no global constructors.
constexpr std::array<size_t, NUM_SENDER_CHANNELS> SENDER_INTERFACE_NUM_BUFFERS = [] {
    std::array<size_t, NUM_SENDER_CHANNELS> out = SENDER_NUM_BUFFERS_ARRAY;
    if constexpr (vc_packed_channel_enabled[0]) {
        for (size_t ch = 0; ch < NUM_SENDER_CHANNELS; ++ch) {
            if (vc_of_sender_channel(ch) == 0) {
                out[ch] = 1;
            }
        }
    }
    return out;
}();

struct SenderChannelInterfaces {
    using All =
        decltype(tt::tt_fabric::
                     EdmChannelWorkerInterfaces<tt::tt_fabric::worker_handshake_noc, SENDER_INTERFACE_NUM_BUFFERS>::make(
                         std::make_index_sequence<NUM_SENDER_CHANNELS>{}));

    // Channel `ch`'s read counter in its connection info: the credits returned so far, which a worker reads when it
    // connects, and the source word of each credit write to it.
    static constexpr uint32_t read_counter_addr(size_t ch) {
        return sender_connection_info_addrs[ch] +
               offsetof(tt::tt_fabric::EDMChannelWorkerLocationInfo, edm_read_counter);
    }

    // Builds every position's interface, serviced or not (once, at init, on an ERISC that serves sender channels): its
    // connection info and semaphore, its starting credits (0 for a worker channel, whose credits are counts; the slot
    // count for a forwarding channel) and a worker channel's credit source word (its read counter).
    __attribute__((noinline)) static void start(
        const std::array<uint32_t, MAX_NUM_SENDER_CHANNELS>& connection_semaphores) {
        new (storage) All{};
        for_each_index<NUM_SENDER_CHANNELS>([&](auto i) { start_one<decltype(i)::value>(connection_semaphores); });
    }

    template <size_t CH>
    static FORCE_INLINE void start_one(const std::array<uint32_t, MAX_NUM_SENDER_CHANNELS>& connection_semaphores) {
        constexpr bool worker = is_sender_channel_worker[CH];  // the host's role, serviced or not
        auto* info =
            reinterpret_cast<volatile tt::tt_fabric::EDMChannelWorkerLocationInfo*>(sender_connection_info_addrs[CH]);
        info->edm_read_counter = 0;
        ASSERT(!worker || connection_semaphores[CH] == worker_connection_semaphore_addrs[CH]);
        new (&of<CH>()) tt::tt_fabric::
            StaticSizedSenderChannelWorkerInterface<tt::tt_fabric::worker_handshake_noc, SENDER_INTERFACE_NUM_BUFFERS[CH]>(
                info,
                /*remote_producer_write_counter (unused)=*/0,
                reinterpret_cast<volatile tt_l1_ptr uint32_t* const>(connection_semaphores[CH]),
                CommandBuffers::worker_credits[CH],
                worker ? 0 : static_cast<uint8_t>(SENDER_INTERFACE_NUM_BUFFERS[CH]),
                worker ? read_counter_addr(CH) : notify_worker_of_read_counter_update_src_address);
    }

    // Channel CH's interface (after start).
    template <size_t CH>
    static FORCE_INLINE auto& of() {
        return std::launder(reinterpret_cast<All*>(storage))->template get<CH>();
    }

private:
    alignas(All) static inline unsigned char storage[sizeof(All)];
};

// A worker channel's connection-semaphore change, one copy for every worker channel: opening caches the worker's credit
// address; closing writes the credits so far (`returned`) into the worker's connection info and signals its teardown
// semaphore. Returns the value the semaphore holds while nothing changes.
__attribute__((noinline)) uint32_t open_or_close_worker_connection(
    tt::tt_fabric::EdmChannelWorkerConnection<tt::tt_fabric::worker_handshake_noc>& connection,
    uint32_t semaphore,
    uint32_t expected,
    uint32_t returned) {
    using namespace tt::tt_fabric::connection_interface;
    if (expected == unused_connection_value) {
        if (connect_is_requested(semaphore)) {
            connection.cache_producer_noc_addr<ENABLE_RISC_CPU_DATA_CACHE, MY_ETH_CHANNEL>();
            return open_connection_value;
        }
        return unused_connection_value;
    }
    if (semaphore == close_connection_request_value) {
        connection.close_connection<true, ENABLE_RISC_CPU_DATA_CACHE>(returned);
        return unused_connection_value;
    }
    return open_connection_value;
}

// A worker channel: a worker on this chip connects at run time (its connection semaphore, checked every pass) and is
// credited with the absolute count of slots credited so far, kept in the channel's read counter; while a worker is
// connected, a 4-byte posted NoC write copies that word to the worker's L1 on the channel's own credit command buffer.
// Where command buffers keep presets that buffer holds the whole command for the connection (programmed at connect,
// and again after the base firmware ran), so a credit is a store and a send request; elsewhere a whole command. The
// credit and the connection event are out of line: a credit goes once per completion group (or ack frame), and its
// constants are built then instead of held in the loop's registers.
template <size_t CH>
struct WorkerChannel {
    static_assert(SenderChannel<CH>::worker);
    static_assert(!sender_ch_live_check_skip[CH], "the host checks every worker channel's connection");
    // Unflushed: the read counter may be rewritten before an earlier write read it; the worker then sees the newer,
    // larger count.
    static_assert(!enable_read_counter_update_noc_flush);

    // Its connection semaphore (compile time; the interface holds the same address), its read counter and its credit
    // command buffer.
    static constexpr uint32_t connection_semaphore_addr = worker_connection_semaphore_addrs[CH];
    static constexpr uint32_t read_counter_addr = SenderChannelInterfaces::read_counter_addr(CH);
    static constexpr uint8_t credit_cmd_buf = CommandBuffers::worker_credits[CH];

    static FORCE_INLINE bool connected(const SenderChannelState<CH>& state) {
        return state.connection_state != tt::tt_fabric::connection_interface::unused_connection_value;
    }

    // The connection, every pass (by rule), from the semaphore the pass's first reads took: a change (open or close
    // request) is handled out of line. Returns whether it changed.
    static FORCE_INLINE bool check_connection(SenderChannelState<CH>& state, uint32_t semaphore) {
        if (semaphore != state.connection_state) {
            const uint32_t returned =
                (SenderChannel<CH>::first_level_ack ? state.progress.first_level_acked : state.progress.completed) +
                wrap_waste_of(state) + split_of(state);
            state.connection_state = connection_event(semaphore, state.connection_state, returned);
            return true;
        }
        return false;
    }

    // `returned` slots in all: into the read counter and, while a worker is connected, from there into the worker's L1.
    // With presets the command is all preset (preset_credit): the credit waits for the buffer and sends it.
    __attribute__((noinline)) static void credit(uint32_t returned, bool worker_connected) {
        constexpr uint32_t source = read_counter_addr;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(source) = returned;
        if (worker_connected) {
            if constexpr (CommandBuffers::presets) {
                noc_wwrite_with_state<
                    noc_mode,
                    credit_cmd_buf,
                    CQ_NOC_sndl,
                    CQ_NOC_SEND,
                    CQ_NOC_WAIT,
                    /*update_counter=*/true,
                    /*posted=*/true>(SenderChannel<CH>::producer_noc, 0, 0, 0);
            } else {
                while (!noc_cmd_buf_ready(SenderChannel<CH>::producer_noc, credit_cmd_buf)) {
                }
                ncrisc_noc_fast_write<noc_mode>(
                    SenderChannel<CH>::producer_noc,
                    credit_cmd_buf,
                    source,
                    interface().cached_worker_semaphore_address,
                    sizeof(uint32_t),
                    NOC_UNICAST_WRITE_VC,
                    /*mcast=*/false,
                    /*linked=*/false,
                    /*num_dests=*/1,
                    /*multicast_path_reserve=*/true,
                    /*posted=*/true);
            }
        }
    }

    // The credit command buffer programmed with the whole credit for the connected worker, where command buffers keep
    // presets: a 4-byte posted write from the read counter to the worker's credit address (its node and its local
    // address, which is on chip: the address's upper half stays as the state call set it).
    __attribute__((noinline)) static void preset_credit() {
        if constexpr (CommandBuffers::presets) {
            const uint64_t worker_credit_addr = interface().cached_worker_semaphore_address;
            ncrisc_noc_write_set_state</*posted=*/true, /*one_packet=*/true>(
                SenderChannel<CH>::producer_noc,
                credit_cmd_buf,
                worker_credit_addr,
                sizeof(uint32_t),
                NOC_UNICAST_WRITE_VC);
            // The buffer is ready (the state call waited for it) and nothing is issued on it until the next credit.
            noc_wwrite_with_state<
                noc_mode,
                credit_cmd_buf,
                CQ_NOC_SnDl,
                CQ_NOC_send,
                CQ_NOC_wait,
                /*update_counter=*/false,
                /*posted=*/true,
                /*update_addr_mid=*/false>(
                SenderChannel<CH>::producer_noc, read_counter_addr, 0, static_cast<uint32_t>(worker_credit_addr));
        }
    }

private:
    static FORCE_INLINE auto& interface() { return SenderChannelInterfaces::of<CH>(); }

    // The shared event, then, where it opened the connection, the credit command buffer preset and the credits
    // returned so far sent. Its own function, so the pass calls one function per channel.
    __attribute__((noinline)) static uint32_t connection_event(
        uint32_t semaphore, uint32_t expected, uint32_t returned) {
        const uint32_t state = open_or_close_worker_connection(interface(), semaphore, expected, returned);
        if (expected == tt::tt_fabric::connection_interface::unused_connection_value &&
            state != tt::tt_fabric::connection_interface::unused_connection_value) {
            preset_credit();
            credit(returned, true);
        }
        return state;
    }
};

// A forwarding channel: a router on this chip facing another direction writes into it. That upstream router connects
// once at init and is credited +n on its free-slots register.
template <size_t CH>
struct ForwardingChannel {
    static_assert(!SenderChannel<CH>::worker);
    // Whether init waits for its upstream router to connect (SENDER_CH_<i>_WAIT_STATIC_CONNECTION; a channel a trimming
    // override forced on has none).
    static constexpr bool waits_for_upstream_router = sender_ch_wait_static_connection[CH];

    // The upstream router's free-slots register, as the interface cached it when that router connected.
    static FORCE_INLINE uint64_t upstream_free_slots_addr() {
        return SenderChannelInterfaces::of<CH>().cached_worker_semaphore_address;
    }

    // +n on the upstream router's free-slots register, at `register_addr` (as the channel's state holds it).
    static FORCE_INLINE void credit(uint64_t register_addr, uint32_t n) {
        noc_inline_dw_write<InlineWriteDst::REG, true>(
            register_addr,
            pack_value_for_inc_on_write_stream_reg_write(n),
            INLINE_WRITE_ALL_BYTES,
            SenderChannel<CH>::producer_noc);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Free-slots registers
// ---------------------------------------------------------------------------------------------------------------------

// The free-slots registers of the channels in MASK, into registers[CH], lowest channel first.
template <uint32_t MASK>
FORCE_INLINE void read_free_slots_registers(uint32_t* registers) {
    if constexpr (MASK != 0) {
        constexpr size_t CH = lowest_bit(MASK);
        registers[CH] = read_stream_raw<SenderChannel<CH>::free_slots_stream>();
        read_free_slots_registers<without_lowest_bit(MASK)>(registers);
    }
}

// The channels in MASK whose free-slots register (in registers[CH]) says they hold a packet, one bit each.
template <uint32_t MASK>
FORCE_INLINE uint32_t channels_holding_packets(const uint32_t* registers) {
    if constexpr (MASK != 0) {
        constexpr size_t CH = lowest_bit(MASK);
        return (static_cast<uint32_t>(SenderChannel<CH>::holds_packet(registers[CH])) << CH) |
               channels_holding_packets<without_lowest_bit(MASK)>(registers);
    } else {
        return 0;
    }
}

// The connection semaphores of the worker channels in WORKERS, into connection_semaphores[CH], lowest channel first.
template <uint32_t WORKERS>
FORCE_INLINE void read_connection_semaphores(uint32_t* connection_semaphores) {
    if constexpr (WORKERS != 0) {
        constexpr size_t CH = lowest_bit(WORKERS);
        connection_semaphores[CH] =
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(WorkerChannel<CH>::connection_semaphore_addr);
        read_connection_semaphores<without_lowest_bit(WORKERS)>(connection_semaphores);
    }
}

// The channels in MASK that hold a packet, one bit each, and the connection semaphores of the worker channels in
// WORKERS (into connection_semaphores[CH]). Every register and semaphore is read first, then the registers are
// tested. Only the one-word result stays live across the pass.
template <uint32_t MASK, uint32_t WORKERS = 0>
FORCE_INLINE uint32_t channels_with_packets(uint32_t* connection_semaphores = nullptr) {
    uint32_t registers[MASK == 0 ? 1 : mask_width(MASK)];
    read_free_slots_registers<MASK>(registers);
    read_connection_semaphores<WORKERS>(connection_semaphores);
    return channels_holding_packets<MASK>(registers);
}

// ---------------------------------------------------------------------------------------------------------------------
// Sending
// ---------------------------------------------------------------------------------------------------------------------

// Sends channel CH's next packet. Precondition: it has a packet and the remote receiver channel has room. Returns false
// when the TX queue was busy (nothing sent). After a send, `completions` holds the completions since `completed` and,
// on first-level-ack VCs, `acks` the ack count, read in the send's second read group so the visit does not wait on
// them. Inlined per channel with its slot bounds, counters and id as immediates: a shared copy is slower on forwards.
template <size_t CH, typename TorusReservation, typename WrapState>
FORCE_INLINE bool send(
    uint32_t& next_slot_addr,
    RemoteProgress<SenderChannel<CH>::vc>& remote,
    uint32_t& sent,
    uint32_t completed,
    uint32_t& completions,
    uint32_t& acks,
    bool& send_yielded,
    TorusReservation& torus_reservation,
    WrapState& wrap) {
    constexpr size_t VC = SenderChannel<CH>::vc;
    // An injection channel's free remote slots to send with: the bubble's two at least, and no more than the remote
    // receiver channel has (or it could never send).
    static_assert(
        !SenderChannel<CH>::bubble_flow_control_injection ||
            (SenderChannel<CH>::is_packed
                 ? (SenderChannel<CH>::remote_free_slots_to_send >= ChannelBufferTraits<VC, true>::q_max &&
                    SenderChannel<CH>::remote_free_slots_to_send + ChannelBufferTraits<VC, true>::q_max <=
                        RemoteReceiverChannel<VC>::num_slots)
                 : (SenderChannel<CH>::remote_free_slots_to_send >= 2 &&
                    SenderChannel<CH>::remote_free_slots_to_send <= RemoteReceiverChannel<VC>::num_slots)),
        "an injection channel sends with at least the bubble reserve and at most all of the remote receiver channel's "
        "capacity free");
    uint32_t slot_addr = next_slot_addr;
    auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(slot_addr);

    uint32_t payload_size = header->get_payload_size_excluding_header();
    const uint32_t status = read_txq_status(sender_txq_id);
    if constexpr (SenderChannel<CH>::is_packed) {
        if (__builtin_expect(payload_size == ChannelBufferTraits<VC, true>::wrap_sentinel_payload_size, 0)) {
            ASSERT(wrap.wrap_waste_q == 0);
            wrap.wrap_at_data_q = sent;
            wrap.wrap_waste_q = static_cast<uint16_t>((SenderChannel<CH>::logical_end_addr - slot_addr) >> 7);
            slot_addr = SenderChannel<CH>::first_slot_addr;
            next_slot_addr = slot_addr;
            header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(slot_addr);
            payload_size = header->get_payload_size_excluding_header();
        }
    }
    const uint32_t size = payload_size + sizeof(PACKET_HEADER_TYPE);
    const uint32_t units = ChannelBufferTraits<VC>::units_of(size);
    if constexpr (SenderChannel<CH>::is_packed) {
        const uint32_t required = SenderChannel<CH>::bubble_flow_control_injection
                                      ? (units + SenderChannel<CH>::remote_free_slots_to_send)
                                      : units;
        if (__builtin_expect(!remote.has_room(required), 0)) {
            if constexpr (enable_deadlock_avoidance) {
                torus_reservation.template note_blocked<SenderChannel<CH>::bubble_flow_control_injection, CH>();
            }
            return false;
        }
    }
    if constexpr (!skip_src_ch_id_update) {
        header->src_ch_id = static_cast<uint8_t>(CH);
    }
    if (txq_busy(status)) {
        send_yielded = true;
        return false;
    }
    if constexpr (ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE) {
        channel_trimming_usage_recorder.set_sender_channel_used(CH);
        channel_trimming_usage_recorder.update_sender_channel_packet_size(CH, static_cast<uint16_t>(size));
    }

    internal_::eth_send_packet_bytes_unsafe(sender_txq_id, slot_addr, remote.next_slot_addr(), size);
    if constexpr (SenderChannel<CH>::is_packed) {
        remote.take_slot(units);
        const uint32_t next = slot_addr + (units << ChannelBufferTraits<VC, true>::log2_quantum);
        next_slot_addr = __builtin_expect(next == SenderChannel<CH>::logical_end_addr, 0)
                             ? SenderChannel<CH>::first_slot_addr
                             : next;
    } else {
        remote.take_slot();
        next_slot_addr = ChannelBufferTraits<VC, false>::advance_addr(
            slot_addr, SenderChannel<CH>::first_slot_addr, SenderChannel<CH>::last_slot_addr);
    }

    // The TX queue's status after the send and the channel's counters, as one read group (without it, a 2D 3-hop row
    // measured about 2 cycles per packet slower at 256 B).
    begin_read_group();
    const uint32_t status_after = read_txq_status(sender_txq_id);
    const uint32_t reported =
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SenderChannel<CH>::completion_counter_addr);
    uint32_t reported_acks = 0;
    if constexpr (SenderChannel<CH>::first_level_ack) {
        reported_acks =
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SenderChannel<CH>::first_level_ack_counter_addr);
    }
    end_read_group();

    increment_local_update_ptr_val<SenderChannel<CH>::free_slots_stream>(1);
    if (txq_busy(status_after)) {
        while (internal_::eth_txq_is_busy(sender_txq_id)) {
        }
    }
    // The remote router's packets-received register +1: after the data, on the same TX queue.
    remote_update_ptr_val<RemoteReceiverChannel<VC>::packets_received_stream, sender_txq_id>(1);
    sent += units;
    if constexpr (telemetry::counts_sent) {
        telemetry::note_sent(size);
    }
    completions = reported - completed;
    if constexpr (SenderChannel<CH>::first_level_ack) {
        acks = reported_acks;
    }
    if constexpr (SenderChannel<CH>::is_packed && enable_deadlock_avoidance) {
        torus_reservation.template note_sent<SenderChannel<CH>::bubble_flow_control_injection, CH>();
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Visits
// ---------------------------------------------------------------------------------------------------------------------

// Slots back to channel CH's producer, `n` more for `returned` in all, by the channel's kind: to a worker, the absolute
// count (out of line); to an upstream router, +n on its free-slots register.
template <size_t CH>
FORCE_INLINE void credit_slots(const SenderChannelState<CH>& state, uint32_t n, uint32_t returned) {
    if constexpr (SenderChannel<CH>::worker) {
        WorkerChannel<CH>::credit(returned + split_of(state), WorkerChannel<CH>::connected(state));
    } else {
        ForwardingChannel<CH>::credit(state.upstream_free_slots_addr, n);
    }
}

// A splitting router (scenario 3): channel CH's next packet goes to the aux router instead of over the link when its
// destination chip's low bit is set (the design's dest_device & 0x1; one path per destination keeps its order). Returns
// whether the packet is the aux router's: then it was relayed, or it waits for room there (never the link). Out of
// line; a template on the relay's type, which is complete only where the sender loop is instantiated.
enum class Split : uint32_t { NO, RELAYED, WAITS };

// The packet in `slot`, for the aux router when its destination chip's low bit is set: relayed if the aux router has
// room, else it waits (never the link). One copy for every channel; a template on the relay's type, which is complete
// only where the sender loop is instantiated, and on the packet header's type, so only a splitting router (a 2D
// fabric's header, which names the destination chip) builds it.
template <typename Target = relay::Target, typename Header = PACKET_HEADER_TYPE>
__attribute__((noinline)) Split split_relay(uint32_t slot) {
    auto* header = reinterpret_cast<volatile tt_l1_ptr Header*>(slot);
    // off until the host enables it: the aux router is connected and its peer's end forwards (owns a plane)
    if ((header->dst_start_chip_id & 1u) == 0 || inter_domain_control()->split_enabled == 0) {
        return Split::NO;
    }
    Target& target = *reinterpret_cast<Target*>(split_target);
    if (!target.admit()) {
        return Split::WAITS;
    }
    const uint32_t size = header->get_payload_size_excluding_header() + sizeof(PACKET_HEADER_TYPE);
    target.relay(slot, size);
    split_count++;
    return Split::RELAYED;
}

// A splitting router (scenario 3): channel CH's next packet goes to the aux router instead of over the link when its
// destination chip's low bit is set (the design's dest_device & 0x1; one path per destination keeps its order). Returns
// whether the packet is the aux router's (relayed, or waiting for room there). Only worker channels split (VC0's, and
// VC1's with VC1): forwarded traffic always takes the router's own link (splitting it is deferred), whichever visit
// path its VC takes.
template <size_t CH>
FORCE_INLINE bool split_packet(SenderChannelState<CH>& state) {
    if constexpr (((SenderChannels::worker_channels >> CH) & 1u) == 0 || vc_of_sender_channel(CH) == 2) {
        return false;
    }
    const uint32_t slot = state.progress.next_slot_addr;
    const Split split = split_relay(slot);
    if (split == Split::RELAYED) {
        state.progress.next_slot_addr = ChannelBufferTraits<SenderChannel<CH>::vc>::advance_addr(
            slot, SenderChannel<CH>::first_slot_addr, SenderChannel<CH>::last_slot_addr);
        increment_local_update_ptr_val<SenderChannel<CH>::free_slots_stream>(1);
        state.split = state.split + 1;
        credit_slots<CH>(
            state, 1, SenderChannel<CH>::first_level_ack ? state.progress.first_level_acked : state.progress.completed);
    }
    return split != Split::NO;
}

// The loop-local VC's worker channel, on the loop's copy of its state (visited every pass): send if it has a packet and
// the remote receiver channel has room, take completions (and first-level acks), credit the worker. (Its connection is
// checked at the top of the pass: check_worker_connection.)
template <size_t CH, typename TorusReservation>
FORCE_INLINE void visit_worker(
    SenderChannelState<CH>& state,
    bool has_packet,
    RemoteProgress<SenderChannel<CH>::vc>& remote,
    bool& send_yielded,
    TorusReservation& torus_reservation) {
    SenderChannelProgress& progress = state.progress;
    uint32_t completions = 0;
    uint32_t sent_acks = 0;  // the ack count the send read (first-level-ack VCs)
    bool sent = false;
    if constexpr (is_inter_domain_split) {
        if (has_packet && split_packet<CH>(state)) {
            has_packet = false;
        }
    }
    bool can_send = SenderChannel<CH>::is_packed
                        ? has_packet
                        : (has_packet && remote.has_room(SenderChannel<CH>::remote_free_slots_to_send));
    if constexpr (SenderChannel<CH>::is_packed && enable_deadlock_avoidance) {
        if (can_send && torus_reservation.template paused<SenderChannel<CH>::bubble_flow_control_injection, CH>()) {
            can_send = false;
        }
    }
    if (can_send) {
        sent = send<CH>(
            progress.next_slot_addr,
            remote,
            progress.sent,
            progress.completed,
            completions,
            sent_acks,
            send_yielded,
            torus_reservation,
            state.wrap);
    }
    // The visit's counters, unless the send read them, as one read group: completions, then acks (first-level-ack VCs),
    // so the acks seen are never fewer than the completions seen. (Measured without the group: some rows up to 3 cycles
    // per packet faster, a VC1 router's 2-hop row 2 slower; it stays.)
    const bool read_completions = !sent && progress.sent != progress.completed;
    const bool read_acks = SenderChannel<CH>::first_level_ack && !sent && progress.sent != progress.first_level_acked;
    uint32_t reported_completions = 0;
    uint32_t reported_acks = sent_acks;
    begin_read_group();
    if (read_completions) {
        reported_completions =
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SenderChannel<CH>::completion_counter_addr);
    }
    if (read_acks) {
        reported_acks =
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SenderChannel<CH>::first_level_ack_counter_addr);
    }
    end_read_group();
    if (read_completions) {
        completions = reported_completions - progress.completed;
    }
    if (completions != 0) {
        remote.add_free_slots(completions);
        progress.completed += completions;
    }
    if constexpr (!SenderChannel<CH>::first_level_ack) {
        uint32_t prod_credits = completions;
        if constexpr (SenderChannel<CH>::is_packed) {
            prod_credits += release_pending_wrap(state.wrap, progress.completed);
        }
        if (prod_credits != 0) {
            credit_slots<CH>(state, prod_credits, progress.completed + wrap_waste_of(state));
        }
    }
    if constexpr (SenderChannel<CH>::first_level_ack) {
        uint32_t acks = 0;
        if ((sent || read_acks) && reported_acks != progress.first_level_acked) {
            acks = reported_acks - progress.first_level_acked;
            progress.first_level_acked = reported_acks;
        }
        if constexpr (SenderChannel<CH>::is_packed) {
            acks += release_pending_wrap(state.wrap, progress.first_level_acked);
        }
        if (acks != 0) {
            credit_slots<CH>(state, acks, progress.first_level_acked + wrap_waste_of(state));
        }
    }
}

// A channel with work whose state stays in memory (a forwarding channel, a later VC's worker channel, or another worker
// channel): send if it has a packet and the remote receiver channel has room, take completions (and acks), credit the
// producer, and keep its bit in `channels_in_flight` equal to "packets not yet completed (or acked)". Fields are taken
// into locals where first needed and written back where changed (the send's read group would make the compiler store
// and reload memory state).
template <size_t CH, typename TorusReservation>
FORCE_INLINE void visit_channel_with_work(
    SenderChannelState<CH>& state,
    uint32_t& channels_in_flight,
    bool has_packet,
    RemoteProgress<SenderChannel<CH>::vc>& remote,
    bool& send_yielded,
    TorusReservation& torus_reservation) {
    if constexpr (is_inter_domain_split) {
        if (has_packet && split_packet<CH>(state)) {
            has_packet = false;
        }
    }
    uint32_t sent = state.progress.sent;
    uint32_t completed = state.progress.completed;
    uint32_t completions = 0;
    uint32_t sent_acks = 0;  // the ack count the send read (first-level-ack VCs)
    bool did_send = false;
    bool can_send = SenderChannel<CH>::is_packed
                        ? has_packet
                        : (has_packet && remote.has_room(SenderChannel<CH>::remote_free_slots_to_send));
    if constexpr (SenderChannel<CH>::is_packed && enable_deadlock_avoidance) {
        if (can_send && torus_reservation.template paused<SenderChannel<CH>::bubble_flow_control_injection, CH>()) {
            can_send = false;
        }
    }
    if (can_send) {
        uint32_t next_slot_addr = state.progress.next_slot_addr;
        did_send = send<CH>(
            next_slot_addr, remote, sent, completed, completions, sent_acks, send_yielded, torus_reservation, state.wrap);
        if (did_send) {
            state.progress.next_slot_addr = next_slot_addr;
            state.progress.sent = sent;
        } else if constexpr (SenderChannel<CH>::is_packed) {
            state.progress.next_slot_addr = next_slot_addr;
        }
    }
    if (!did_send && sent != completed) {
        completions =
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SenderChannel<CH>::completion_counter_addr) - completed;
    }
    if (completions != 0) {
        remote.add_free_slots(completions);
        completed += completions;
        state.progress.completed = completed;
    }
    if constexpr (!SenderChannel<CH>::first_level_ack) {
        uint32_t prod_credits = completions;
        if constexpr (SenderChannel<CH>::is_packed) {
            prod_credits += release_pending_wrap(state.wrap, completed);
        }
        if (prod_credits != 0) {
            credit_slots<CH>(state, prod_credits, completed + wrap_waste_of(state));
        }
    }
    bool busy = sent != completed;
    if constexpr (SenderChannel<CH>::first_level_ack) {
        uint32_t acks = 0;
        if (sent != state.progress.first_level_acked) {
            const uint32_t reported_acks =
                did_send
                    ? sent_acks
                    : *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SenderChannel<CH>::first_level_ack_counter_addr);
            acks = reported_acks - state.progress.first_level_acked;
            if (acks != 0) {
                state.progress.first_level_acked += acks;
            }
        }
        if constexpr (SenderChannel<CH>::is_packed) {
            acks += release_pending_wrap(state.wrap, state.progress.first_level_acked);
        }
        if (acks != 0) {
            credit_slots<CH>(state, acks, state.progress.first_level_acked + wrap_waste_of(state));
        }
        busy = busy || sent != state.progress.first_level_acked;
    }
    if constexpr (SenderChannel<CH>::is_packed) {
        busy = busy || state.wrap.wrap_waste_q != 0;
    }
    channels_in_flight = busy ? (channels_in_flight | (1u << CH)) : (channels_in_flight & ~(1u << CH));
    keep_in_memory(state);
}

// ---------------------------------------------------------------------------------------------------------------------
// Where the channel states live, and the loop
// ---------------------------------------------------------------------------------------------------------------------

// Every serviced VC's send state (vcs.get<VC>()) and every other channel's state (forwarding.get<CH>(),
// other_workers.get<CH>()). The loop-local VC's send state (its remote receiver progress and worker channel state) is
// copied into a local of run()'s loop, so it can stay in registers. Every other state stays in memory: visited only
// when the pass's reads show it work (a packet held, or packets in flight: channels_in_flight), its fields taken into
// locals where first needed, written back where changed, and kept in memory after the visit (keep_in_memory), so it
// does not take the loop-local VC's registers (measured without that: forwarding rows 6 to 9 cycles per packet slower,
// single-ERISC rows about 8). A one-ERISC router keeps every state in memory. The accessors are templates on VC so an
// absent VC's state is named only in template-dependent code.
using ForwardingChannelStates = Each<SenderChannels::forwarding_channels, SenderChannelState>;

// An inter-domain router's forwarding channels' states, carried across its sessions in place: SenderChannelStates
// names them through CarriedForwarding (a copy in and out was a memcpy). Constant-initialized: a kernel runs no
// constructors.
ForwardingChannelStates carried_forwarding;
struct CarriedForwarding {
    template <size_t CH>
    FORCE_INLINE auto& get() {
        return carried_forwarding.template get<CH>();
    }
};

struct SenderChannelStates {
    Each<SenderChannels::serviced_vcs, SenderVcState> vcs;
    [[no_unique_address]] std::conditional_t<is_inter_domain_router, CarriedForwarding, ForwardingChannelStates>
        forwarding;
    [[no_unique_address]] Each<SenderChannels::other_worker_channels, SenderChannelState> other_workers;
    [[no_unique_address]] Present<vc_packed_channel_enabled[0] && enable_deadlock_avoidance, PackedTorusReservation, 4>
        torus_reservation{};

    // The VC whose send state run() carries as a loop local: the lowest VC this router sends on (channel trimming can
    // leave a router sending on VC2 and not VC0). 0 where it sends on none: then nothing is visited.
    static constexpr size_t loop_local_vc =
        SenderChannels::serviced_vcs != 0 ? lowest_bit(SenderChannels::serviced_vcs) : 0;

    // Whether VC's channels are visited every pass (the loop-local VC's), or only when they show work.
    template <size_t VC>
    static constexpr bool visited_every_pass = VC == loop_local_vc;

    // The loop-local VC's send state in place: what run() copies at its start; a one-ERISC router visits on it in
    // place. Without a sender VC (SenderChannels::serviced_vcs == 0), the states themselves: no visit uses it.
    template <size_t VC = loop_local_vc>
    FORCE_INLINE auto& loop_local_progress() {
        if constexpr (((SenderChannels::serviced_vcs >> VC) & 1u) != 0) {
            return vcs.template get<VC>();
        } else {
            return *this;
        }
    }

    template <size_t VC, typename LoopCopy>
    FORCE_INLINE SenderVcState<VC>& progress_for(LoopCopy& loop_copy) {
        if constexpr (VC == loop_local_vc) {
            return loop_copy;
        } else {
            return vcs.template get<VC>();
        }
    }

    // After a later VC's visit: its remote receiver progress put back where it changed (`remote`, taken as `taken` at
    // the visit's start). (The loop-local VC is visited on its state in place.)
    template <size_t VC>
    FORCE_INLINE void after_visit(
        SenderVcState<VC>& send_state, const RemoteProgress<VC>& taken, const RemoteProgress<VC>& remote) {
        static_assert(VC != loop_local_vc);
        if (remote != taken) {
            send_state.remote = remote;
        }
    }
};

// The forwarding channels in MASK that have a packet (`holding`) or packets in flight (`channels_in_flight`), lowest
// channel first.
template <uint32_t MASK, typename Remote>
FORCE_INLINE void visit_forwarding_channels(
    SenderChannelStates& states, uint32_t holding, uint32_t& channels_in_flight, Remote& remote, bool& send_yielded) {
    if constexpr (MASK != 0) {
        constexpr size_t CH = lowest_bit(MASK);
        const bool has_packet = ((holding >> CH) & 1u) != 0;
        if (has_packet || ((channels_in_flight >> CH) & 1u) != 0) {
            visit_channel_with_work<CH>(
                states.forwarding.template get<CH>(),
                channels_in_flight,
                has_packet,
                remote,
                send_yielded,
                states.torus_reservation);
        }
        visit_forwarding_channels<without_lowest_bit(MASK)>(states, holding, channels_in_flight, remote, send_yielded);
    }
}

}  // namespace fabric_router::sender

#include "router_inter_domain_sender.hpp"

namespace fabric_router::sender {

template <uint32_t MASK, typename Remote>
FORCE_INLINE void visit_other_worker_channels(
    SenderChannelStates& states, uint32_t holding, uint32_t& channels_in_flight, Remote& remote, bool& send_yielded) {
    if constexpr (MASK != 0) {
        constexpr size_t CH = lowest_bit(MASK);
        const bool has_packet = ((holding >> CH) & 1u) != 0;
        if (has_packet || ((channels_in_flight >> CH) & 1u) != 0) {
            visit_channel_with_work<CH>(
                states.other_workers.template get<CH>(),
                channels_in_flight,
                has_packet,
                remote,
                send_yielded,
                states.torus_reservation);
        }
        visit_other_worker_channels<without_lowest_bit(MASK)>(
            states, holding, channels_in_flight, remote, send_yielded);
    }
}

// VC's channels against its remote receiver progress (`remote`): its worker channel (visited every pass where VC is the
// loop-local VC, otherwise when it holds a packet or has packets in flight), then its other worker channels and its
// forwarding channels, each group skipped with one test when none holds a packet or has packets in flight.
template <size_t VC, typename Remote>
FORCE_INLINE void visit_channels(
    SenderChannelStates& states,
    SenderVcState<VC>& send_state,
    Remote& remote,
    uint32_t holding,
    uint32_t& channels_in_flight,
    bool& send_yielded) {
    if constexpr (SenderVc<VC>::has_worker_channel) {
        constexpr size_t CH = SenderVc<VC>::worker_channel;
        const bool has_packet = ((holding >> CH) & 1u) != 0;
        if constexpr (SenderChannelStates::visited_every_pass<VC>) {
            visit_worker<CH>(send_state.worker, has_packet, remote, send_yielded, states.torus_reservation);
        } else if (has_packet || ((channels_in_flight >> CH) & 1u) != 0) {
            visit_channel_with_work<CH>(
                send_state.worker, channels_in_flight, has_packet, remote, send_yielded, states.torus_reservation);
        }
    }
    if constexpr (SenderVc<VC>::other_worker_channels != 0) {
        if (((holding | channels_in_flight) & SenderVc<VC>::other_worker_channels) != 0) {
            visit_other_worker_channels<SenderVc<VC>::other_worker_channels>(
                states, holding, channels_in_flight, remote, send_yielded);
        }
    }
    if constexpr (SenderVc<VC>::forwarding_channels != 0) {
        if (((holding | channels_in_flight) & SenderVc<VC>::forwarding_channels) != 0) {
            if constexpr (forwards_out_of_line<SenderVc<VC>::forwarding_channels, VC>) {
                visit_forwarding_channels_out_of_line<SenderVc<VC>::forwarding_channels>(
                    states, holding, channels_in_flight, remote, send_yielded);
            } else {
                visit_forwarding_channels<SenderVc<VC>::forwarding_channels>(
                    states, holding, channels_in_flight, remote, send_yielded);
            }
        }
    }
}

// VC's visit, on its send state where SenderChannelStates places it: its free-slots registers (when not read with the
// pass's first reads), then its channels. A later VC is skipped with one test when none of its channels has work;
// otherwise its remote receiver progress is taken into a local and put back where it changed (after_visit).
template <size_t VC, typename LoopCopy>
FORCE_INLINE void visit_vc(
    LoopCopy& loop_copy,
    SenderChannelStates& states,
    uint32_t holding_at_pass_start,
    uint32_t& channels_in_flight,
    bool& send_yielded) {
    if constexpr (SenderVc<VC>::sender_channels != 0) {
        uint32_t holding = holding_at_pass_start;
        if constexpr (!SenderVc<VC>::reads_free_slots_at_pass_start) {
            holding = channels_with_packets<SenderVc<VC>::sender_channels>();
        }
        SenderVcState<VC>& send_state = states.template progress_for<VC>(loop_copy);
        if constexpr (SenderChannelStates::visited_every_pass<VC>) {
            visit_channels<VC>(states, send_state, send_state.remote, holding, channels_in_flight, send_yielded);
        } else if constexpr (remote_progress_vc<VC> != VC) {
            // forwarding channels only, out of line, on another VC's progress in place
            static_assert(SenderChannelStates::visited_every_pass<remote_progress_vc<VC>>);
            static_assert(SenderVc<VC>::worker_channels == 0);
            if (((holding | channels_in_flight) & SenderVc<VC>::sender_channels) == 0) {
                return;
            }
            visit_forwarding_channels_out_of_line<SenderVc<VC>::forwarding_channels>(
                states,
                holding,
                channels_in_flight,
                states.template progress_for<remote_progress_vc<VC>>(loop_copy).remote,
                send_yielded);
        } else {
            if (((holding | channels_in_flight) & SenderVc<VC>::sender_channels) == 0) {
                return;
            }
            const RemoteProgress<VC> taken = send_state.remote;
            RemoteProgress<VC> remote = taken;
            visit_channels<VC>(states, send_state, remote, holding, channels_in_flight, send_yielded);
            states.template after_visit<VC>(send_state, taken, remote);
        }
    }
}

// Packets sent so far on the forwarding channels in MASK.
template <uint32_t MASK>
FORCE_INLINE uint32_t forwarded(SenderChannelStates& states) {
    if constexpr (MASK != 0) {
        return states.forwarding.template get<lowest_bit(MASK)>().progress.sent +
               forwarded<without_lowest_bit(MASK)>(states);
    } else {
        return 0;
    }
}

template <uint32_t MASK>
FORCE_INLINE uint32_t sent_by_other_workers(SenderChannelStates& states) {
    if constexpr (MASK != 0) {
        return states.other_workers.template get<lowest_bit(MASK)>().progress.sent +
               sent_by_other_workers<without_lowest_bit(MASK)>(states);
    } else {
        return 0;
    }
}

// Packets sent so far on VC's worker channel (0 where it has none).
template <size_t VC, typename LoopCopy>
FORCE_INLINE uint32_t sent_by_worker(LoopCopy& loop_copy, SenderChannelStates& states) {
    if constexpr (SenderVc<VC>::has_worker_channel) {
        return states.template progress_for<VC>(loop_copy).worker.progress.sent;
    } else {
        return 0;
    }
}

// Packets sent so far on every channel (a round attempted a send if this changed or a send yielded; read by the idle
// context switch only).
template <typename LoopCopy>
FORCE_INLINE uint32_t total_sent(LoopCopy& loop_copy, SenderChannelStates& states) {
    return forwarded<SenderChannels::forwarding_channels>(states) +
           sent_by_other_workers<SenderChannels::other_worker_channels>(states) + split_count +
           sent_by_worker<0>(loop_copy, states) + sent_by_worker<1>(loop_copy, states) +
           sent_by_worker<2>(loop_copy, states);
}

// Whether a sender channel holds a packet (telemetry, once per round; the pass's register groups).
FORCE_INLINE bool any_channel_holds_packet() {
    return (channels_with_packets<SenderChannels::read_at_pass_start>() |
            channels_with_packets<SenderChannels::serviced & ~SenderChannels::read_at_pass_start>()) != 0;
}

// The base firmware may have used the command buffers (router commands, the context switch): program each connected
// worker channel's credit command buffer again (a no-op where command buffers are not preset).
template <size_t VC, typename LoopCopy>
FORCE_INLINE void restore_worker_credit_preset(LoopCopy& loop_copy, SenderChannelStates& states) {
    if constexpr (CommandBuffers::presets && SenderVc<VC>::has_worker_channel) {
        constexpr size_t CH = SenderVc<VC>::worker_channel;
        if (WorkerChannel<CH>::connected(states.template progress_for<VC>(loop_copy).worker)) {
            WorkerChannel<CH>::preset_credit();
        }
    }
}
template <uint32_t MASK>
FORCE_INLINE void restore_other_worker_credit_presets(SenderChannelStates& states) {
    if constexpr (CommandBuffers::presets && MASK != 0) {
        constexpr size_t CH = lowest_bit(MASK);
        if (WorkerChannel<CH>::connected(states.other_workers.template get<CH>())) {
            WorkerChannel<CH>::preset_credit();
        }
        restore_other_worker_credit_presets<without_lowest_bit(MASK)>(states);
    }
}
template <typename LoopCopy>
FORCE_INLINE void restore_worker_credit_presets(LoopCopy& loop_copy, SenderChannelStates& states) {
    restore_worker_credit_preset<0>(loop_copy, states);
    restore_worker_credit_preset<1>(loop_copy, states);
    restore_worker_credit_preset<2>(loop_copy, states);
    restore_other_worker_credit_presets<SenderChannels::other_worker_channels>(states);
}

// VC's worker channels' connections (every pass, by rule), from the semaphores the pass's first reads took
// (`connection_semaphores[CH]`).
template <uint32_t MASK>
FORCE_INLINE void check_other_worker_connections(SenderChannelStates& states, const uint32_t* connection_semaphores) {
    if constexpr (MASK != 0) {
        constexpr size_t CH = lowest_bit(MASK);
        WorkerChannel<CH>::check_connection(states.other_workers.template get<CH>(), connection_semaphores[CH]);
        check_other_worker_connections<without_lowest_bit(MASK)>(states, connection_semaphores);
    }
}
template <size_t VC, typename LoopCopy>
FORCE_INLINE void check_worker_connection(
    LoopCopy& loop_copy, SenderChannelStates& states, const uint32_t* connection_semaphores) {
    if constexpr (SenderVc<VC>::has_worker_channel) {
        constexpr size_t CH = SenderVc<VC>::worker_channel;
        WorkerChannel<CH>::check_connection(
            states.template progress_for<VC>(loop_copy).worker, connection_semaphores[CH]);
    }
    check_other_worker_connections<SenderVc<VC>::other_worker_channels>(states, connection_semaphores);
}

// One pass over the sender channels: the first reads, each worker channel's connection, then one visit per VC. Also the
// sender half of a single-ERISC router's pass.
template <typename LoopCopy>
FORCE_INLINE void pass(
    LoopCopy& loop_copy, SenderChannelStates& states, uint32_t& channels_in_flight, bool& send_yielded) {
    constexpr uint32_t worker_channels = SenderChannels::worker_channels;
    // Indexed by sender channel, so up to the highest worker channel; at least 1, as an array can't be empty.
    constexpr uint32_t semaphore_slots = std::max<uint32_t>(1, mask_width(worker_channels));
    uint32_t connection_semaphores[semaphore_slots];
    const uint32_t holding =
        channels_with_packets<SenderChannels::read_at_pass_start, worker_channels>(connection_semaphores);
    check_worker_connection<0>(loop_copy, states, connection_semaphores);
    check_worker_connection<1>(loop_copy, states, connection_semaphores);
    check_worker_connection<2>(loop_copy, states, connection_semaphores);
    visit_vc<0>(loop_copy, states, holding, channels_in_flight, send_yielded);
    visit_vc<1>(loop_copy, states, holding, channels_in_flight, send_yielded);
    visit_vc<2>(loop_copy, states, holding, channels_in_flight, send_yielded);
}

// The sender's round state: every loop's round counters, whether a send yielded this round (the TX queue was busy) and
// the packets sent before it (for the idle context switch and telemetry). In memory, as RoundCounters: the loops touch
// it once per round, and on the rare yields.
struct SenderRound {
    RoundCounters counters;
    bool send_yielded = false;
    uint32_t sent_at_round_start = 0;
    uint32_t split_at_round_start = 0;  // split_count then: split packets left over the NoC, not this router's link
};

// The sender's work before a round's passes: nothing yielded yet, the packets sent so far (for the idle context switch
// and telemetry), telemetry's round start. (run() and the single-ERISC loop.)
template <typename LoopCopy>
FORCE_INLINE void before_round(SenderRound& round, LoopCopy& loop_copy, SenderChannelStates& states) {
    round.send_yielded = false;
    round.sent_at_round_start = total_sent(loop_copy, states);
    round.split_at_round_start = split_count;
    if constexpr (telemetry::any_option) {
        telemetry::round_start</*SENDER=*/true>();
    }
}

// The sender's work after a round's passes: end_round (router commands; the idle context switch when no send was
// attempted), telemetry's round end (RECEIVER: the loop runs the receiver too; rx_register_empty for its heartbeat),
// and the credit presets again where the base firmware ran. (run() and the single-ERISC loop.)
template <bool RECEIVER, typename LoopCopy, typename RxRegisterEmpty>
FORCE_INLINE void after_round(
    SenderRound& round, LoopCopy& loop_copy, SenderChannelStates& states, RxRegisterEmpty rx_register_empty) {
    const bool firmware_ran = end_round(
        round.counters,
        !IDLE_CONTEXT_SWITCHING || round.send_yielded || total_sent(loop_copy, states) != round.sent_at_round_start);
    if constexpr (telemetry::any_option) {
        // telemetry counts what crossed this router's link: not split packets (the aux router counts them as it sends)
        telemetry::round_end</*SENDER=*/true, RECEIVER>(
            [] { return any_channel_holds_packet(); },
            rx_register_empty,
            total_sent(loop_copy, states) - round.sent_at_round_start - (split_count - round.split_at_round_start));
    }
    if (firmware_ran) {
        restore_worker_credit_presets(loop_copy, states);
    }
}

// At the loop's start: each forwarding channel's upstream router's free-slots register address, as its interface cached
// it when that router connected (wait_for_upstream_routers). (MASK: the forwarding channels left to start.)
template <uint32_t MASK = SenderChannels::forwarding_channels>
FORCE_INLINE void start_forwarding_channels(SenderChannelStates& states) {
    if constexpr (MASK != 0) {
        constexpr size_t CH = lowest_bit(MASK);
        states.forwarding.template get<CH>().upstream_free_slots_addr =
            ForwardingChannel<CH>::upstream_free_slots_addr();
        start_forwarding_channels<without_lowest_bit(MASK)>(states);
    }
}

// The sender loop: rounds of passes over the sender channels, with router commands between runs of rounds. A function
// of its own: its code depends only on this body, and once-per-round work is out of line (router_round.hpp).
__attribute__((noinline)) void run() {
    SenderChannelStates states;
    start_forwarding_channels(states);
    // carried through the loop (SenderChannelStates). An inter-domain router builds it as states built theirs (copying
    // that, with its peer progress set at connect, called memcpy); states' own is never read
    auto loop_copy = [&] {
        constexpr size_t VC = SenderChannelStates::loop_local_vc;
        if constexpr (is_inter_domain_router && ((SenderChannels::serviced_vcs >> VC) & 1u) != 0) {
            return SenderVcState<VC>{};
        } else {
            return states.loop_local_progress();
        }
    }();
    uint32_t channels_in_flight = 0;  // the channels kept in memory with packets not yet completed (or acked)

    SenderRound round;
    while (!terminating() && !disconnect_requested()) {
        if (!start_running()) {
            continue;
        }
        restore_worker_credit_presets(loop_copy, states);
        while (next_round()) {
            before_round(round, loop_copy, states);
            for (size_t n = 0; n < iterations_between_ctx_switch_and_teardown_checks; n++) {
                pass(loop_copy, states, channels_in_flight, round.send_yielded);
            }
            after_round<false>(round, loop_copy, states, [] { return false; });
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Init (out of line, once)
// ---------------------------------------------------------------------------------------------------------------------

// Before the Ethernet handshake and any producer connects (both ERISCs, before their first sync), every sender channel,
// serviced or not: its free-slots register at its slot count, its first-level-ack and completion registers at 0 where
// its VC takes stream credits. Positions past the router's own channels (arrays sized for the widest router) have none.
__attribute__((noinline)) void init_channel_streams() {
    constexpr size_t own_channels =
        ACTUAL_VC0_SENDER_CHANNELS + ACTUAL_VC1_SENDER_CHANNELS + ACTUAL_VC2_SENDER_CHANNELS;
    for_each_index<own_channels>([](auto ch) {
        constexpr size_t CH = decltype(ch)::value;
        constexpr size_t position = fabric_position_for_compact_sender(CH);
        constexpr size_t vc = vc_of_sender_channel(CH);
        if constexpr (ChannelBufferTraits<vc>::is_packed) {
            init_ptr_val<sender_free_slots_streams[position]>(ChannelBufferTraits<vc>::doorbell_init);
        } else {
            init_ptr_val<sender_free_slots_streams[position]>(SENDER_NUM_BUFFERS_ARRAY[CH]);
        }
        init_stream_if_used<to_sender_packets_acked_streams[position]>(0);
        init_stream_if_used<to_sender_packets_completed_streams[position]>(0);
    });
}

template <size_t CH>
FORCE_INLINE void reset_connection(
    const std::array<uint32_t, MAX_NUM_SENDER_CHANNELS>& connection_semaphores,
    const std::array<uint32_t, MAX_NUM_SENDER_CHANNELS>& producer_cursors) {
    *reinterpret_cast<volatile uint32_t*>(connection_semaphores[CH]) = 0;
    auto* cursor = reinterpret_cast<volatile uint32_t*>(producer_cursors[CH]);
    for (size_t w = 0; w < sizeof(tt::tt_fabric::SenderChannelProducerCursor) / sizeof(uint32_t); ++w) {
        cursor[w] = 0;
    }
}

// At init, first: each serviced channel's connection semaphore (its runtime arg's address) at 0, and its
// producer-cursor block zeroed (the producer reads the whole block when it connects).
FORCE_INLINE void reset_connections(
    const std::array<uint32_t, MAX_NUM_SENDER_CHANNELS>& connection_semaphores,
    const std::array<uint32_t, MAX_NUM_SENDER_CHANNELS>& producer_cursors) {
    for_each_index<NUM_SENDER_CHANNELS>([&](auto i) {
        constexpr size_t CH = decltype(i)::value;
        if constexpr (is_sender_channel_serviced[CH]) {
            reset_connection<CH>(connection_semaphores, producer_cursors);
        }
    });
}

template <bool PACKED, typename Allocs = channel_allocs>
FORCE_INLINE void init_sender_channel_buffers() {
    if constexpr (PACKED) {
        for_each_index<NUM_SENDER_CHANNELS>([](auto ch) {
            constexpr size_t CH = decltype(ch)::value;
            constexpr size_t vc = vc_of_sender_channel(CH);
            constexpr uint32_t base = Allocs::template Entry<SENDER_TO_ENTRY_IDX[CH]>::base_address;
            if constexpr (ChannelBufferTraits<vc>::is_packed) {
                for (size_t j = 0; j < sizeof(PACKET_HEADER_TYPE) / sizeof(uint32_t); ++j) {
                    reinterpret_cast<volatile uint32_t*>(base)[j] = 0;
                }
            } else {
                constexpr uint32_t slots = SENDER_NUM_BUFFERS_ARRAY[CH];
                uint32_t addr = base;
                for (uint32_t i = 0; i < slots; ++i) {
#pragma GCC unroll 1
                    for (size_t j = 0; j < sizeof(PACKET_HEADER_TYPE) / sizeof(uint32_t); ++j) {
                        reinterpret_cast<volatile uint32_t*>(addr)[j] = 0;
                    }
                    addr += channel_buffer_size;
                }
            }
        });
    } else {
        auto sender_channels =
            SenderChannelBuffersFromAllocs<PACKET_HEADER_TYPE, Allocs, SENDER_TO_ENTRY_IDX>::make();
        sender_channels.template init<Allocs>(channel_buffer_size, sizeof(PACKET_HEADER_TYPE));
    }
}

// At init, before the Ethernet handshake: the channels' slot buffers, then their interfaces.
FORCE_INLINE void set_up_channels(const std::array<uint32_t, MAX_NUM_SENDER_CHANNELS>& connection_semaphores) {
    init_sender_channel_buffers<vc_packed_channel_enabled[0]>();
    SenderChannelInterfaces::start(connection_semaphores);
}

// While init waits for an upstream router, the base firmware's routing runs once per this many polls.
constexpr uint32_t POLLS_PER_ROUTING_RUN = 100000;

// What init's wait for an upstream router does besides polling the connect request: on Blackhole it ends on
// termination and runs the base firmware's routing every POLLS_PER_ROUTING_RUN polls. On Wormhole it polls the connect
// request alone, as the fabric's Wormhole routers always have; the Ethernet handshake's waits there skip the
// termination check too (fabric_router_eth_handshake.hpp).
constexpr bool connect_wait_checks_termination = is_blackhole_arch;
constexpr bool connect_wait_runs_routing = is_blackhole_arch;

// Waits until an upstream router asks to connect on `connection_semaphore`, or termination where the wait checks it.
// One body for every channel. Cold (optimized for size): it runs only until that router connects.
__attribute__((noinline, cold)) void wait_for_connect_request(volatile tt_l1_ptr uint32_t* connection_semaphore) {
    uint32_t polls = 0;
    while (!connect_is_requested(*connection_semaphore) && !(connect_wait_checks_termination && terminating())) {
        router_invalidate_l1_cache<ENABLE_RISC_CPU_DATA_CACHE>();
        if constexpr (connect_wait_runs_routing) {
            if (polls++ == POLLS_PER_ROUTING_RUN) {
                polls = 0;
                fabric_run_routing();
            }
        }
    }
}

// Waits for each forwarding channel's upstream router to connect where the host has it wait, and caches that router's
// free-slots register address in the channel's interface (after SenderChannelInterfaces::start).
__attribute__((noinline)) void wait_for_upstream_routers() {
    for_each_index<NUM_SENDER_CHANNELS>([](auto i) {
        constexpr size_t CH = decltype(i)::value;
        if constexpr (((SenderChannels::forwarding_channels >> CH) & 1u) != 0) {
            if constexpr (ForwardingChannel<CH>::waits_for_upstream_router) {
                auto& interface = SenderChannelInterfaces::of<CH>();
                wait_for_connect_request(interface.connection_live_semaphore);
                interface.template cache_producer_noc_addr<ENABLE_RISC_CPU_DATA_CACHE, USE_DYNAMIC_CREDIT_ADDR>();
            }
        }
    });
}

}  // namespace fabric_router::sender
