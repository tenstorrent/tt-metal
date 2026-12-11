// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Downstream connections: the routers on this chip that a receiver channel forwards packets to (one per other
// direction in 2D, one in 1D). For each, the receiver keeps its progress (the next slot in the downstream sender
// channel and the slots known free there) and its link (the channel's first slot, the downstream's NoC coordinate and
// credit register; set at init from the runtime args).
//
// Credits: this router keeps a local copy of each downstream sender channel's free-slots register, which the downstream
// increments as it frees slots. A forward decrements both (the downstream's is its doorbell); the known-free count is a
// lower bound of the local copy, re-read only at zero, so an admit usually reads no register.
//
// Names: a downstream's name is its direction in 2D (so a packet's action bits are its downstreams), 0 for 1D's one
// downstream; its entry is its index in the host's compact order, which the tables keep (downstream_entry maps a name
// to its entry); its dense index is its index among the entries the runtime args list.
//
// UDM: packets for this chip go to the fabric's relay, a Tensix kernel that does their NoC work on this chip; to the
// receiver it is one more downstream (Relay). How forwards use their command buffers: "Forward command buffers" below.

#include "hostdevcommon/fabric_router_runtime_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/adapters/fabric_adapter_utils.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"

#include "router_common.hpp"

namespace fabric_router {

// ---------------------------------------------------------------------------------------------------------------------
// Downstreams of a VC
// ---------------------------------------------------------------------------------------------------------------------

// The host's downstream args exist per VC for the VCs that forward to other routers: VC0, VC1, and VC2 on inter-domain
// fabrics (VC<n>_DOWNSTREAM_EDM_SIZE, DOWNSTREAM_SENDER_NUM_BUFFERS_ARRAY, the runtime args' per-VC blocks).
constexpr std::array<size_t, 3> DOWNSTREAM_EDM_COUNT_BY_VC = {
    VC0_DOWNSTREAM_EDM_SIZE, VC1_DOWNSTREAM_EDM_SIZE, VC2_DOWNSTREAM_EDM_SIZE};

// The host's placement of this router's traffic on each downstream router, per VC that forwards to routers: 4 bits per
// downstream entry (the host's compact order), holding the fabric position of the sender channel there that takes
// traffic arriving from this router's direction (DOWNSTREAM_VC<n>_SENDER_POSITIONS). The host owns the placement: it
// reads the channel off the downstream router's own producer-slot mapping, so the router does not derive it.
constexpr uint32_t downstream_sender_position_bits = 4;
constexpr std::array<uint32_t, 3> DOWNSTREAM_SENDER_POSITIONS_BY_VC = {
    NAMED_CT_ARG("DOWNSTREAM_VC0_SENDER_POSITIONS"),
    NAMED_CT_ARG("DOWNSTREAM_VC1_SENDER_POSITIONS"),
    NAMED_CT_ARG("DOWNSTREAM_VC2_SENDER_POSITIONS")};
static_assert(
    MAX_NUM_SENDER_CHANNELS <= (1u << downstream_sender_position_bits),
    "a fabric position does not fit in a DOWNSTREAM_VC<n>_SENDER_POSITIONS field");

// The downstreams a router can forward to on VC, one bit per name. In 2D, the directions with an entry, but an
// E/W-facing router inside a mesh never turns a packet onto N/S (Y first); intermesh routers (a landing decodes Y
// first) and routers on a mesh's edge (an exit may leave in any direction) can. In 1D, downstream 0.
template <size_t VC>
constexpr uint32_t live_downstreams() {
    if constexpr (is_2d) {
        return Routing2DCodec::live_downstreams<static_cast<eth_chan_directions>(my_direction)>(
            DOWNSTREAM_EDM_COUNT_BY_VC[VC],
            is_intermesh_router,
            // VC2 over the domain's mesh turns by the domain's axes, which this router's facing doesn't give
            is_intramesh_router_on_edge || (VC == 2 && vc2_domain));
    } else {
        // In 1d, we either have one downstream or none
        return DOWNSTREAM_EDM_COUNT_BY_VC[VC] > 0 ? 1u : 0u;
    }
}

// Whether VC's forwards can use the destination preset of their forward buffer pair: no receiver channel here
// forwards on VC (any_forwards_on_vc), or VC goes to the same downstreams as the VC that presets the pair (the lowest
// VC forwarded on it, CommandBuffers::presets_forward_pair).
template <size_t VC>
constexpr bool shares_pair_destination() {
    if constexpr (!any_forwards_on_vc(VC)) {
        return true;
    } else {
        constexpr size_t owner = lowest_bit(CommandBuffers::vcs_on_forward_pair(VC));
        return live_downstreams<VC>() == live_downstreams<owner>();
    }
}
// Whether VC's forwards go to one live downstream, the one its pair's preset holds (true where nothing forwards on VC).
template <size_t VC>
constexpr bool has_one_destination() {
    if constexpr (!any_forwards_on_vc(VC)) {
        return true;
    } else {
        return popcount(live_downstreams<VC>()) == 1 && shares_pair_destination<VC>();
    }
}
// Whether every VC forwarded on VC's forward buffer pair has one destination, the same (has_one_destination).
template <size_t VC, size_t... VCs>
constexpr bool pair_has_one_destination(std::index_sequence<VCs...>) {
    constexpr uint32_t pair = CommandBuffers::vcs_on_forward_pair(VC);
    return ((((pair >> VCs) & 1u) == 0 || has_one_destination<VCs>()) && ...);
}

// The downstream routers of VC, as the host sets them. CREDIT_VC: the VC whose local credit registers keep this
// router's copies of their free slots (VC's own; an inter-domain router's scatter bank keeps VC2's in VC0's, which a
// perimeter router has no use for: is_inter_domain_scatter).
template <size_t VC, size_t CREDIT_VC = VC>
struct DownstreamTraits {
    static constexpr size_t vc = VC;
    static_assert(VC < DOWNSTREAM_EDM_COUNT_BY_VC.size(), "the host lists downstream routers for VC0, VC1 and VC2");
    static constexpr size_t count = DOWNSTREAM_EDM_COUNT_BY_VC[VC];
    // the host records a bank's ring size where it lists the bank (a scatter bank: as VC0's)
    static constexpr uint32_t num_slots = DOWNSTREAM_SENDER_NUM_BUFFERS_ARRAY[CREDIT_VC];
    static constexpr bool is_packed = ChannelBufferTraits<VC>::is_packed;
    // The last slot's offset from the ring's base (the ring wraps after it) for FIXED_SLOT;
    // logical span in bytes (N_q << 7) for PACKED.
    static constexpr uint32_t last_slot_offset =
        is_packed ? (num_slots << 7) : ChannelBufferTraits<VC, false>::last_slot_offset(num_slots);
    static constexpr uint32_t logical_span_bytes = num_slots << 7;
    static constexpr uint8_t data_cmd_buf = CommandBuffers::forward_data[VC];
    static constexpr uint8_t sync_cmd_buf = CommandBuffers::forward_credits[VC];
    static constexpr uint8_t noc = tt::tt_fabric::edm_to_downstream_noc;

    // This router's local copy of entry ENTRY's free-slots register (the downstream credits it as it sends).
    template <size_t ENTRY>
    static constexpr uint32_t local_credit_stream = local_downstream_credit_streams[CREDIT_VC][ENTRY];
    // The position the direction ranking gives entry ENTRY's sender channel for this router's traffic: VC's first
    // forwarding position (VC0's channel 0 is its worker channel), plus this router's direction's compact index on the
    // downstream; a 1D downstream has one forwarding channel. Only forwarding_position's check reads it.
    template <size_t ENTRY>
    static constexpr size_t ranked_forwarding_position() {
        constexpr size_t first = VC == 0 ? 1 : VC == 1 ? VC1_FABRIC_POSITION_START : VC2_FABRIC_POSITION_START;
        if constexpr (is_2d) {
            constexpr size_t facing = static_cast<size_t>(downstream_direction(ENTRY));
            return first + compact_index_on(facing, static_cast<size_t>(my_direction));
        } else {
            return first;
        }
    }
    // Entry ENTRY's sender channel for traffic arriving from this router's direction, by its fabric position, as the
    // host placed it (DOWNSTREAM_SENDER_POSITIONS_BY_VC).
    template <size_t ENTRY>
    static constexpr size_t forwarding_position() {
        static_assert(ENTRY * downstream_sender_position_bits < 32, "the host packs the positions in one word");
        constexpr size_t position =
            (DOWNSTREAM_SENDER_POSITIONS_BY_VC[VC] >> (ENTRY * downstream_sender_position_bits)) &
            ((1u << downstream_sender_position_bits) - 1);
        // While every router of a fabric has the same sender layout, the host's placement is the direction ranking
        // (ranked_forwarding_position). This check holds the host to it until routers' layouts differ, when it goes.
        static_assert(
            position == ranked_forwarding_position<ENTRY>(),
            "the host's downstream sender position differs from the direction ranking");
        return position;
    }
    // That channel's free-slots register, on the downstream.
    template <size_t ENTRY>
    static constexpr uint32_t remote_credit_stream = sender_free_slots_streams[forwarding_position<ENTRY>()];

    // Whether VC's forwards go to one destination for the whole run, which its forward buffer pair then keeps
    // (FullPresetForwards): the router picks no downstream at run time (not intermesh, not on a mesh's edge), and every
    // VC forwarded on the pair has one live downstream (every 1D router; an E/W-facing 2D router inside a mesh), the
    // same. Otherwise the pair is partially preset, so no VC's commands overwrite another's preset. Not where VC2 over
    // the domain's mesh is on the pair: its downstreams are the domain's, which the pair's owner VC may not have.
    static constexpr bool one_destination = !is_intermesh_router && !is_intermesh_router_on_edge &&
                                            !is_intramesh_router_on_edge &&
                                            !(vc2_domain && ((CommandBuffers::vcs_on_forward_pair(VC) >> 2) & 1u)) &&
                                            pair_has_one_destination<VC>(std::make_index_sequence<MAX_NUM_VCS>{});

    static_assert(count > 0 && count <= max_downstreams);
    static_assert(num_slots <= stream_count_mask);
};

// Forward command buffers. Every forward to a router is two commands on its VC's forwarding command buffers
// (CommandBuffers: the host's RX_CH_<n>_FWD_DATA_ / FWD_SYNC_CMD_BUF_ID): the packet on the data buffer, then -1 on the
// destination's free-slots register (its doorbell) on the credit buffer. Which fields stay programmed between forwards
// is decided at compile time, per VC (ForwardCommands, below):
//   - one destination for the whole run (DownstreamTraits::one_destination): the buffers keep it (FullPresetForwards);
//   - several destinations: the buffers keep only what no forward changes (PartialPresetForwards);
//   - no presets (CommandBuffers::forward_presets false): every forward writes its whole commands (StatelessForwards).

// Set once at init from the runtime args.
struct DownstreamLink {
    uint32_t first_slot_addr;  // the downstream sender channel's first slot
    uint32_t noc_coord;        // the downstream's NoC coordinate (stateless and partially preset forwards)
    uint64_t credit_noc_addr;  // the downstream's free-slots register (stateless credits)

    // The NoC address of `addr` on the downstream.
    FORCE_INLINE uint64_t noc_addr(uint32_t addr) const {
        return (static_cast<uint64_t>(noc_coord) << NOC_ADDR_COORD_SHIFT) | addr;
    }
};

// The slot after `slot` in a channel whose slots start at `first_slot_addr` and end at `last_slot_offset` from it.
template <size_t VC>
FORCE_INLINE uint32_t slot_after(uint32_t slot, uint32_t first_slot_addr, uint32_t last_slot_offset) {
    return slot == first_slot_addr + last_slot_offset
               ? first_slot_addr
               : slot + ChannelBufferTraits<VC, false>::stride_bytes;
}

// A downstream sender channel's progress: changes with every forward.
struct DownstreamSenderChannelProgress {
    uint32_t free_slots;      // slots known free there (a lower bound of the local credit register)
    uint32_t next_slot_addr;  // its next slot
};

// A stateless forward's two commands: the packet into `dst` on the node at `link`, tagged with `trid`, then -1 on the
// node's free-slots register (its doorbell).
template <uint8_t NOC, uint8_t DATA_CMD_BUF>
FORCE_INLINE void forward_stateless(
    const DownstreamLink& link, uint32_t dst, uint32_t src_addr, uint32_t size_bytes, uint8_t trid) {
    noc_async_write_one_packet_with_trid</*update_counter=*/is_blackhole_arch, /*posted=*/true>(
        src_addr, link.noc_addr(dst), size_bytes, trid, DATA_CMD_BUF, NOC);
    noc_inline_dw_write<InlineWriteDst::REG>(
        link.credit_noc_addr, pack_value_for_inc_on_write_stream_reg_write(-1), INLINE_WRITE_ALL_BYTES, NOC);
}

// ---------------------------------------------------------------------------------------------------------------------
// Forward command forms (one interface: preset(args) once after the opens, forward<ENTRY>(...) per packet)
// ---------------------------------------------------------------------------------------------------------------------

// The downstream connections of one VC as the runtime args describe them: which entries have a downstream (one bit
// each), and for those, by dense index, first slot address, location-info and registration addresses on the
// downstream, this router's teardown semaphore for it, and the NoC coordinates (packed, one byte per dense index).
struct DownstreamArgs {
    uint32_t entries;
    const uint32_t* first_slot_addrs;
    const uint32_t* location_info_addrs;
    const uint32_t* registration_addrs;
    const uint32_t* teardown_sems;
    uint32_t noc_x_packed;
    uint32_t noc_y_packed;
};

FORCE_INLINE uint32_t dense_noc_x(const DownstreamArgs& args, uint32_t dense) {
    return (args.noc_x_packed >> (dense * 8)) & 0xFF;
}
FORCE_INLINE uint32_t dense_noc_y(const DownstreamArgs& args, uint32_t dense) {
    return (args.noc_y_packed >> (dense * 8)) & 0xFF;
}

// Read-only 4-byte wrap sentinel address in L1 (payload_size_bytes = 0xFFFF) for zero-overhang packed sender rings.
// Reuses edm_local_tensix_sync_ptr_addr (16B-aligned L1, unused without UDM/Tensix mux); offset by the 16B lane of
// payload_size_bytes (40 & 0xF == 8) so NoC 4-byte writes match src/dst lane alignment; initialized in receiver::run().
constexpr uint32_t packed_wrap_sentinel_lane =
    offsetof(tt::tt_fabric::PacketHeaderBase<PACKET_HEADER_TYPE>, payload_size_bytes) & 0xFu;
static_assert(packed_wrap_sentinel_lane + sizeof(uint32_t) <= 16);
constexpr uint32_t packed_wrap_sentinel_l1_addr = edm_local_tensix_sync_ptr_addr + packed_wrap_sentinel_lane;

// No presets: every forward writes its whole commands.
template <size_t VC>
struct StatelessForwards {
    using Traits = DownstreamTraits<VC>;

    __attribute__((noinline)) static void preset(const DownstreamArgs&) {}

    template <size_t ENTRY>
    FORCE_INLINE static void forward(
        const DownstreamLink& link, uint32_t dst, uint32_t src_addr, uint32_t size_bytes, uint8_t trid) {
        forward_stateless<Traits::noc, Traits::data_cmd_buf>(link, dst, src_addr, size_bytes, trid);
    }

    __attribute__((noinline)) static void write_wrap_sentinel(
        const DownstreamLink& link, uint32_t dst, uint8_t trid) {
        noc_async_write_one_packet_with_trid</*update_counter=*/is_blackhole_arch, /*posted=*/true>(
            packed_wrap_sentinel_l1_addr,
            link.noc_addr(dst + offsetof(tt::tt_fabric::PacketHeaderBase<PACKET_HEADER_TYPE>, payload_size_bytes)),
            sizeof(uint32_t),
            trid,
            Traits::data_cmd_buf,
            Traits::noc);
    }
};

// One destination for the whole run: the buffers keep the downstream's coordinate and credit register, programmed
// once at init; each forward sets its ring slot, length and go (and, where several VCs share the preset, its credit
// register).
template <size_t VC>
struct FullPresetForwards {
    using Traits = DownstreamTraits<VC>;

    // After the opens: program the buffers with VC's one live downstream (every forwarding VC's: they share it).
    __attribute__((noinline)) static void preset(const DownstreamArgs& args) {
        constexpr size_t entry = downstream_entry(lowest_bit(live_downstreams<VC>()));
        if ((args.entries >> entry) & 1u) {
            constexpr uint8_t noc_vc = tt::tt_fabric::forward_noc_vc;
            const uint32_t dense = popcount(args.entries & ((1u << entry) - 1));  // entries below it with a downstream
            const uint32_t x = dense_noc_x(args, dense);
            const uint32_t y = dense_noc_y(args, dense);
            noc_async_write_one_packet_with_trid_set_state</*posted=*/true>(
                get_noc_addr(x, y, 0, Traits::noc), Traits::data_cmd_buf, Traits::noc, noc_vc);
            noc_inline_dw_write_set_state</*posted=*/true, /*set_val=*/true>(
                get_noc_addr(
                    x, y, get_stream_reg_write_addr(Traits::template remote_credit_stream<entry>), Traits::noc),
                pack_value_for_inc_on_write_stream_reg_write(-1),
                INLINE_WRITE_ALL_BYTES,
                Traits::sync_cmd_buf,
                Traits::noc,
                noc_vc);
        }
    }

    template <size_t ENTRY>
    FORCE_INLINE static void forward(
        const DownstreamLink&, uint32_t dst, uint32_t src_addr, uint32_t size_bytes, uint8_t trid) {
        // The two commands' buffers' ready states are read as a pair, so the reads overlap instead of each being a lone
        // read inside the NoC API; a buffer not ready is waited for just before its command. Only this ERISC issues on
        // them, so a buffer seen ready stays ready until its next command. Blackhole counts the write (issue 28758).
        const bool data_ready = noc_cmd_buf_ready(Traits::noc, Traits::data_cmd_buf);
        const bool sync_ready = noc_cmd_buf_ready(Traits::noc, Traits::sync_cmd_buf);
        if (!data_ready) {
            while (!noc_cmd_buf_ready(Traits::noc, Traits::data_cmd_buf));
        }
        ncrisc_noc_set_transaction_id</*skip_cmdbuf_chk=*/true>(Traits::noc, Traits::data_cmd_buf, trid);
        ncrisc_noc_write_with_state<
            DM_DEDICATED_NOC,
            /*posted=*/true,
            /*update_counter=*/is_blackhole_arch,
            /*one_packet=*/false,
            /*skip_cmdbuf_chk=*/true>(Traits::noc, Traits::data_cmd_buf, src_addr, dst, size_bytes);
        // The credit register, where it is set on every forward (credit_register_varies): one command-buffer register
        // write.
        if (!sync_ready) {
            while (!noc_cmd_buf_ready(Traits::noc, Traits::sync_cmd_buf));
        }
        noc_inline_dw_write_with_state<
            /*update_addr_lo=*/credit_register_varies,
            /*update_counter=*/false,
            /*posted=*/true,
            /*update_addr_hi=*/false,
            /*update_val=*/false,
            InlineWriteDst::REG,
            /*skip_cmdbuf_chk=*/true>(
            0,
            get_stream_reg_write_addr<Traits::template remote_credit_stream<ENTRY>>(),
            Traits::sync_cmd_buf,
            Traits::noc);
    }

    __attribute__((noinline)) static void write_wrap_sentinel(const DownstreamLink&, uint32_t dst, uint8_t trid) {
        while (!noc_cmd_buf_ready(Traits::noc, Traits::data_cmd_buf));
        ncrisc_noc_set_transaction_id</*skip_cmdbuf_chk=*/true>(Traits::noc, Traits::data_cmd_buf, trid);
        ncrisc_noc_write_with_state<
            DM_DEDICATED_NOC,
            /*posted=*/true,
            /*update_counter=*/is_blackhole_arch,
            /*one_packet=*/false,
            /*skip_cmdbuf_chk=*/true>(
            Traits::noc,
            Traits::data_cmd_buf,
            packed_wrap_sentinel_l1_addr,
            dst + offsetof(tt::tt_fabric::PacketHeaderBase<PACKET_HEADER_TYPE>, payload_size_bytes),
            sizeof(uint32_t));
    }

private:
    // Whether a forward sets its credit register: where several VCs share the preset (their credit registers differ),
    // and on deadlock-avoiding routers, where every forward re-programs it to the address the preset holds
    // (conservative: not shown to be needed).
    static constexpr bool credit_register_varies =
        enable_deadlock_avoidance || popcount(CommandBuffers::vcs_on_forward_pair(VC)) > 1;
};

// Several destinations: the buffers keep the fields no forward changes, preset at init: the data write's control
// (posted, static VC) and high address word, the credit's control, value (-1), byte enables and high address word. Each
// forward writes only its own: the data write's transaction ID, source, destination node and address, and length; the
// credit's register and node. VCs whose forwards share buffers share the preset (their invariant fields are the same).
template <size_t VC>
struct PartialPresetForwards {
    using Traits = DownstreamTraits<VC>;

    // After the opens: preset the forwarding buffers' invariant fields, from the lowest VC on them
    // (CommandBuffers::presets_forward_pair). The destination node in the preset is a placeholder: every forward writes
    // its own.
    __attribute__((noinline)) static void preset(const DownstreamArgs&) {
        static_assert(CommandBuffers::presets_forward_pair(VC), "VCs on one pair of buffers share one preset");
        preset_cmd_bufs();
    }

    // The packet into `dst` on the node at `link`, tagged with `trid`, then -1 on that node's free-slots register. The
    // two buffers' ready states are read as a pair and tested together: when either is busy (rare), both are waited for
    // before either command, so no ready state is held across the data command.
    template <size_t ENTRY>
    FORCE_INLINE static void forward(
        const DownstreamLink& link, uint32_t dst, uint32_t src_addr, uint32_t size_bytes, uint8_t trid) {
        // Read once: the register writes below store through uint32_t pointers, which may alias the field.
        const uint32_t node = link.noc_coord;
        const bool data_ready = noc_cmd_buf_ready(Traits::noc, Traits::data_cmd_buf);
        const bool credit_ready = noc_cmd_buf_ready(Traits::noc, Traits::sync_cmd_buf);
        if (!(data_ready & credit_ready)) {
            while (!noc_cmd_buf_ready(Traits::noc, Traits::data_cmd_buf));
            while (!noc_cmd_buf_ready(Traits::noc, Traits::sync_cmd_buf));
        }
        ncrisc_noc_set_transaction_id</*skip_cmdbuf_chk=*/true>(Traits::noc, Traits::data_cmd_buf, trid);
        noc_wwrite_with_state<
            DM_DEDICATED_NOC,
            Traits::data_cmd_buf,
            CQ_NOC_SNDL,
            CQ_NOC_SEND,
            CQ_NOC_wait,
            /*update_counter=*/is_blackhole_arch,
            /*posted=*/true,
            /*update_addr_mid=*/false>(Traits::noc, src_addr, node, dst, size_bytes);
        noc_inline_dw_write_with_state<
            /*update_addr_lo=*/true,
            /*update_counter=*/false,
            /*posted=*/true,
            /*update_addr_hi=*/true,
            /*update_val=*/false,
            InlineWriteDst::REG,
            /*skip_cmdbuf_chk=*/true>(
            0,
            get_stream_reg_write_addr<Traits::template remote_credit_stream<ENTRY>>(),
            Traits::sync_cmd_buf,
            Traits::noc,
            node);
    }

    __attribute__((noinline)) static void write_wrap_sentinel(
        const DownstreamLink& link, uint32_t dst, uint8_t trid) {
        const uint32_t node = link.noc_coord;
        while (!noc_cmd_buf_ready(Traits::noc, Traits::data_cmd_buf));
        ncrisc_noc_set_transaction_id</*skip_cmdbuf_chk=*/true>(Traits::noc, Traits::data_cmd_buf, trid);
        noc_wwrite_with_state<
            DM_DEDICATED_NOC,
            Traits::data_cmd_buf,
            CQ_NOC_SNDL,
            CQ_NOC_SEND,
            CQ_NOC_wait,
            /*update_counter=*/is_blackhole_arch,
            /*posted=*/true,
            /*update_addr_mid=*/false>(
            Traits::noc,
            packed_wrap_sentinel_l1_addr,
            node,
            dst + offsetof(tt::tt_fabric::PacketHeaderBase<PACKET_HEADER_TYPE>, payload_size_bytes),
            sizeof(uint32_t));
    }

private:
    __attribute__((noinline)) static void preset_cmd_bufs() {
        constexpr uint8_t noc_vc = tt::tt_fabric::forward_noc_vc;
        noc_async_write_one_packet_with_trid_set_state</*posted=*/true>(0, Traits::data_cmd_buf, Traits::noc, noc_vc);
        noc_inline_dw_write_set_state</*posted=*/true, /*set_val=*/true>(
            0,
            pack_value_for_inc_on_write_stream_reg_write(-1),
            INLINE_WRITE_ALL_BYTES,
            Traits::sync_cmd_buf,
            Traits::noc,
            noc_vc);
    }
};

// How VC's forwards use their command buffers, chosen at compile time.
template <size_t VC>
using ForwardCommands = std::conditional_t<
    !CommandBuffers::forward_presets,
    StatelessForwards<VC>,
    std::conditional_t<DownstreamTraits<VC>::one_destination, FullPresetForwards<VC>, PartialPresetForwards<VC>>>;

// UDM's relay: a ring of LOCAL_RELAY_NUM_BUFFERS slots in the relay's L1 that takes the whole packet, and a free-slots
// register the relay increments as it frees slots, of which this router keeps a local copy. Its forwards are stateless,
// on its VC's forward command buffer.
struct Relay {
    static constexpr size_t vc = 0;  // UDM routers have VC0 only
    static constexpr uint32_t num_slots = LOCAL_RELAY_NUM_BUFFERS;
    static constexpr uint32_t last_slot_offset = (num_slots - 1) * channel_buffer_size;
    static constexpr uint32_t local_credit_stream = tensix_relay_local_free_slots_stream_id;

    DownstreamLink link;  // set at init
    DownstreamSenderChannelProgress progress;

    // The relay has a free slot. Its known count is tested first; its local credit register is re-read only when that
    // is used up.
    FORCE_INLINE bool admit() {
        if (progress.free_slots == 0) {
            progress.free_slots = read_stream_count<local_credit_stream>();
        }
        return progress.free_slots != 0;
    }

    // The whole packet into the relay's next slot, tagged with `trid` (the slot's completion waits for it), then its
    // credits.
    FORCE_INLINE void forward(uint32_t src_addr, uint32_t size_bytes, uint8_t trid) {
        using Traits = DownstreamTraits<vc>;
        const uint32_t dst = progress.next_slot_addr;
        forward_stateless<Traits::noc, Traits::data_cmd_buf>(link, dst, src_addr, size_bytes, trid);
        progress.next_slot_addr = slot_after<vc>(dst, link.first_slot_addr, last_slot_offset);
        progress.free_slots--;
        increment_local_update_ptr_val<local_credit_stream>(-1);
    }
};

// The downstream connections of one VC as the receiver loop uses them: each downstream sender channel's progress, and
// the links set at init. Holding the links by value puts a forward's slot bounds at a fixed offset from its progress,
// one load away. CREDIT_VC: DownstreamTraits'.
template <size_t VC, size_t CREDIT_VC = VC>
struct Downstreams {
    using Traits = DownstreamTraits<VC, CREDIT_VC>;
    static constexpr uint32_t live = live_downstreams<VC>();

    std::array<DownstreamSenderChannelProgress, Traits::count> progress;  // by entry
    std::array<DownstreamLink, Traits::count> links;                      // by entry, set at init

    // Every downstream in `forward_to` (live names, one bit each) has at least `units` free units (1 slot for
    // FIXED_SLOT, q quanta for PACKED). The known counts are tested first; only when one the packet needs is used up
    // are the live local credit registers re-read, as one group.
    FORCE_INLINE bool admit(uint32_t forward_to, uint32_t units = 1u) {
        if (!any_without_free_units<live>(forward_to, units)) {
            return true;
        }
        uint32_t raw[Traits::count];  // by entry
        begin_read_group();
        read_local_credits<live>(raw);
        end_read_group();
        set_free_slots<live>(raw);
        return !any_without_free_units<live>(forward_to, units);
    }

    // One full-packet copy into downstream NAME, tagged with `trid`, then its credits.
    template <size_t NAME>
    FORCE_INLINE void forward(uint32_t src_addr, uint32_t size_bytes, uint8_t trid, uint32_t units = 1u) {
        constexpr size_t entry = downstream_entry(NAME);
        DownstreamSenderChannelProgress& downstream = progress[entry];
        if constexpr (Traits::is_packed) {
            const uint32_t first = links[entry].first_slot_addr;
            const uint32_t end = first + Traits::logical_span_bytes;
            const uint32_t bytes = units << 7;
            uint32_t dst = downstream.next_slot_addr;
            uint32_t total_units = units;
            if (__builtin_expect(dst + bytes > end, 0)) {
                ForwardCommands<VC>::write_wrap_sentinel(links[entry], dst, trid);
                total_units = ((end - dst) >> 7) + units;
                dst = first;
            }
            ForwardCommands<VC>::template forward<entry>(links[entry], dst, src_addr, size_bytes, trid);
            const uint32_t next = dst + bytes;
            downstream.next_slot_addr = __builtin_expect(next == end, 0) ? first : next;
            downstream.free_slots -= total_units;
            increment_local_update_ptr_val_masked<Traits::template local_credit_stream<entry>>(
                -static_cast<int32_t>(total_units));
        } else {
            const uint32_t dst = downstream.next_slot_addr;
            ForwardCommands<VC>::template forward<entry>(links[entry], dst, src_addr, size_bytes, trid);
            downstream.next_slot_addr = slot_after<VC>(dst, links[entry].first_slot_addr, Traits::last_slot_offset);
            downstream.free_slots--;
            increment_local_update_ptr_val<Traits::template local_credit_stream<entry>>(-1);
        }
    }

    // Forwards to every downstream in `forward_to` (live names), lowest name first.
    FORCE_INLINE void forward_all(
        uint32_t forward_to, uint32_t src_addr, uint32_t size_bytes, uint8_t trid, uint32_t units = 1u) {
        forward_each<live>(forward_to, src_addr, size_bytes, trid, units);
    }

private:
    // Per-packet helpers recurse over a mask of names rather than take per-bit closures: a lambda capturing the loop's
    // state can keep that state in memory.

    // Whether a downstream in NAMES that `forward_to` needs lacks `units` known free units. Bitwise & and | on the
    // tests: no branch per downstream. For FIXED_SLOT (`units == 1`), `free_slots < 1u` compiles to `seqz`.
    template <uint32_t NAMES>
    FORCE_INLINE bool any_without_free_units(uint32_t forward_to, uint32_t units) const {
        if constexpr (NAMES != 0) {
            constexpr size_t name = lowest_bit(NAMES);
            if constexpr (Traits::is_packed) {
                constexpr size_t entry = downstream_entry(name);
                const uint32_t dst = progress[entry].next_slot_addr;
                const uint32_t end = links[entry].first_slot_addr + Traits::logical_span_bytes;
                const uint32_t bytes = units << 7;
                const uint32_t need = dst + bytes > end ? (((end - dst) >> 7) + units) : units;
                return ((((forward_to >> name) & 1u) != 0) & (progress[entry].free_slots < need)) |
                       any_without_free_units<without_lowest_bit(NAMES)>(forward_to, units);
            } else {
                return ((((forward_to >> name) & 1u) != 0) & (progress[downstream_entry(name)].free_slots == 0)) |
                       any_without_free_units<without_lowest_bit(NAMES)>(forward_to, units);
            }
        } else {
            return false;
        }
    }

    // The local credit registers of the downstreams in NAMES, into raw[] (by entry), lowest name first.
    template <uint32_t NAMES>
    FORCE_INLINE static void read_local_credits(uint32_t* raw) {
        if constexpr (NAMES != 0) {
            constexpr size_t entry = downstream_entry(lowest_bit(NAMES));
            raw[entry] = read_stream_raw<Traits::template local_credit_stream<entry>>();
            read_local_credits<without_lowest_bit(NAMES)>(raw);
        }
    }

    template <uint32_t NAMES>
    FORCE_INLINE void set_free_slots(const uint32_t* raw) {
        if constexpr (NAMES != 0) {
            constexpr size_t entry = downstream_entry(lowest_bit(NAMES));
            progress[entry].free_slots = raw[entry] & stream_count_mask;
            set_free_slots<without_lowest_bit(NAMES)>(raw);
        }
    }

    template <uint32_t NAMES>
    FORCE_INLINE void forward_each(
        uint32_t forward_to, uint32_t src_addr, uint32_t size_bytes, uint8_t trid, uint32_t units) {
        if constexpr (NAMES != 0) {
            constexpr size_t name = lowest_bit(NAMES);
            if (((forward_to >> name) & 1u) != 0) {
                forward<name>(src_addr, size_bytes, trid, units);
            }
            forward_each<without_lowest_bit(NAMES)>(forward_to, src_addr, size_bytes, trid, units);
        }
    }
};

// An inter-domain router's scatter bank (is_inter_domain_scatter): VC2's downstream routers on the partner plane. Kept
// off the hot path and small: one out-of-line admit and one out-of-line forward, by runtime index; the forward is
// stateless, then puts back the forward buffers' partial preset (the bank shares VC2's buffers).

// The VC2 downstream args the forward buffers' preset is made from (a full preset names its destination), kept from
// init so a scatter forward can put the preset back. They point into kernel_main's runtime args, live for the run.
inline DownstreamArgs scatter_preset_args{};

template <typename Bank>  // Downstreams<2, 0>; a template, so a router without VC2 never names its traits
__attribute__((noinline)) bool scatter_admit(Bank& bank, uint32_t forward_to) {
    for (uint32_t names = forward_to; names != 0; names &= names - 1) {
        const size_t entry = downstream_entry(__builtin_ctz(names));
        auto& progress = bank.progress[entry];
        if (progress.free_slots == 0) {
            progress.free_slots =
                NOC_STREAM_READ_REG(
                    local_downstream_credit_streams[0][entry], STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX) &
                stream_count_mask;
            if (progress.free_slots == 0) {
                return false;
            }
        }
    }
    return true;
}

template <typename Bank>
__attribute__((noinline)) void scatter_forward_all(
    Bank& bank, uint32_t forward_to, uint32_t src_addr, uint32_t size_bytes, uint8_t trid) {
    using Traits = typename Bank::Traits;
    for (uint32_t names = forward_to; names != 0; names &= names - 1) {
        const size_t entry = downstream_entry(__builtin_ctz(names));
        auto& progress = bank.progress[entry];
        const auto& link = bank.links[entry];
        const uint32_t dst = progress.next_slot_addr;
        while (!noc_cmd_buf_ready(Traits::noc, Traits::data_cmd_buf)) {
        }
        forward_stateless<Traits::noc, Traits::data_cmd_buf>(link, dst, src_addr, size_bytes, trid);
        progress.next_slot_addr = slot_after<Traits::vc>(dst, link.first_slot_addr, Traits::last_slot_offset);
        progress.free_slots--;
        increment_local_update_ptr_val(static_cast<uint8_t>(local_downstream_credit_streams[0][entry]), -1);
    }
    if constexpr (CommandBuffers::forward_presets) {
        while (!noc_cmd_buf_ready(Traits::noc, Traits::data_cmd_buf)) {
        }
        // the pair's preset is its lowest forwarding VC's (CommandBuffers::presets_forward_pair)
        ForwardCommands<lowest_bit(CommandBuffers::vcs_on_forward_pair(Traits::vc))>::preset(scatter_preset_args);
    }
}

// The receiver's downstream connections: the downstream routers of each VC a receiver channel here forwards on
// (any_forwards_on_vc: VC0's, VC1's, VC2's), and UDM's relay, each where this router has it. In memory (the receiver
// loop takes them by reference): only forwards touch them, so they stay out of the registers every packet needs.
struct DownstreamConnections {
    [[no_unique_address]] Present<any_forwards_on_vc(0), Downstreams<0>, 0> vc0;
    [[no_unique_address]] Present<any_forwards_on_vc(1), Downstreams<1>, 1> vc1;
    [[no_unique_address]] Present<any_forwards_on_vc(2), Downstreams<2>, 3> vc2;
    [[no_unique_address]] Present<udm_mode, Relay, 2> relay;
    // An inter-domain router's scatter bank: VC2's downstream routers on the partner plane (is_inter_domain_scatter).
    [[no_unique_address]] Present<is_inter_domain_scatter && any_forwards_on_vc(2), Downstreams<2, 0>, 4> vc2_scatter;

    // VC's downstream routers.
    template <size_t VC>
    FORCE_INLINE auto& of() {
        static_assert(any_forwards_on_vc(VC));
        if constexpr (VC == 0) {
            return vc0;
        } else if constexpr (VC == 1) {
            return vc1;
        } else {
            return vc2;
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Init (out of line, once)
// ---------------------------------------------------------------------------------------------------------------------

// Before the Ethernet handshake: zero the teardown semaphores, set the local credit copies to the ring size, fill the
// links and the progress.
template <size_t VC, size_t CREDIT_VC>
__attribute__((noinline)) void init_downstreams(Downstreams<VC, CREDIT_VC>& downstreams, const DownstreamArgs& args) {
    using Traits = DownstreamTraits<VC, CREDIT_VC>;
    auto& links = downstreams.links;
    uint32_t dense = 0;
    for_each_index<Traits::count>([&](auto entry_constant) {
        constexpr size_t entry = decltype(entry_constant)::value;
        links[entry] = {0, 0, 0};
        if ((args.entries >> entry) & 1u) {
            *reinterpret_cast<volatile uint32_t*>(args.teardown_sems[dense]) = 0;
            init_ptr_val<Traits::template local_credit_stream<entry>>(Traits::num_slots);
            const uint32_t x = dense_noc_x(args, dense);
            const uint32_t y = dense_noc_y(args, dense);
            links[entry].first_slot_addr = args.first_slot_addrs[dense];
            links[entry].noc_coord = static_cast<uint32_t>(get_noc_addr(x, y, 0) >> NOC_ADDR_COORD_SHIFT);
            links[entry].credit_noc_addr = get_noc_addr(
                x, y, get_stream_reg_write_addr(Traits::template remote_credit_stream<entry>), Traits::noc);
            dense++;
        }
        downstreams.progress[entry] = {/*free_slots=*/0, /*next_slot_addr=*/links[entry].first_slot_addr};
    });
}

// Opens the connection at dense index `dense` of `args`: registers this router with the downstream as its producer,
// its credits to go to `credit_register` (this router's local copy of the downstream's free slots). One body for every
// connection.
__attribute__((noinline)) void open_downstream(const DownstreamArgs& args, uint32_t dense, uint32_t credit_register) {
    // Blackhole opens router-to-router connections with non-posted writes.
    constexpr bool posted = !is_blackhole_arch;
    const uint32_t x = dense_noc_x(args, dense);
    const uint32_t y = dense_noc_y(args, dense);
    const uint32_t teardown_sem = args.teardown_sems[dense];
    tt::tt_fabric::connection::open_start</*SEND_CREDIT_ADDR=*/false, posted, tt::tt_fabric::worker_handshake_noc>(
        args.location_info_addrs[dense], credit_register, teardown_sem, x, y);
    tt::tt_fabric::connection::open_finish<posted, tt::tt_fabric::worker_handshake_noc>(
        args.registration_addrs[dense], reinterpret_cast<volatile uint32_t*>(teardown_sem), x, y);
}

// After the handshake: open each connection.
template <size_t VC, size_t CREDIT_VC = VC>
__attribute__((noinline)) void open_downstreams(const DownstreamArgs& args) {
    using Traits = DownstreamTraits<VC, CREDIT_VC>;
    uint32_t dense = 0;
    for_each_index<Traits::count>([&](auto entry_constant) {
        constexpr size_t entry = decltype(entry_constant)::value;
        if ((args.entries >> entry) & 1u) {
            open_downstream(args, dense, get_stream_reg_write_addr(Traits::template local_credit_stream<entry>));
            dense++;
        }
    });
}

// UDM: the relay connection as the runtime args give it (hostdevcommon/fabric_router_runtime_args.h).
using RelayArgs = tt::tt_fabric::RouterRelay;
using NoRelayArgs = tt::tt_fabric::RouterNoRelay;

// UDM, before the Ethernet handshake: this router's copy of the relay's free slots set to its ring size, the link and
// its progress set. Nothing on other routers (the types are then absent, NoRelayArgs).
template <typename RelayT, typename Args>
__attribute__((noinline)) void init_relay(RelayT& relay, const Args& args) {
    if constexpr (udm_mode) {
        ASSERT(args.present);
        init_ptr_val<Relay::local_credit_stream>(Relay::num_slots);
        relay.link.first_slot_addr = args.first_slot_addr;
        relay.link.noc_coord = static_cast<uint32_t>(get_noc_addr(args.noc_x, args.noc_y, 0) >> NOC_ADDR_COORD_SHIFT);
        relay.link.credit_noc_addr = get_noc_addr(
            args.noc_x,
            args.noc_y,
            get_stream_reg_write_addr(args.free_slots_stream),
            tt::tt_fabric::edm_to_downstream_noc);
        relay.progress = {/*free_slots=*/0, /*next_slot_addr=*/relay.link.first_slot_addr};
    }
}

// UDM, after the downstream routers: open the relay connection (persistent; never closed), as a router's is opened.
template <typename Args>
__attribute__((noinline)) void open_relay(const Args& args) {
    if constexpr (udm_mode) {
        constexpr bool posted = !is_blackhole_arch;
        tt::tt_fabric::connection::open_start</*SEND_CREDIT_ADDR=*/false, posted, tt::tt_fabric::worker_handshake_noc>(
            args.location_info,
            get_stream_reg_write_addr(Relay::local_credit_stream),
            args.teardown_word,
            args.noc_x,
            args.noc_y);
        tt::tt_fabric::connection::open_finish<posted, tt::tt_fabric::worker_handshake_noc>(
            args.registration, reinterpret_cast<volatile uint32_t*>(args.teardown_word), args.noc_x, args.noc_y);
    }
}

}  // namespace fabric_router
