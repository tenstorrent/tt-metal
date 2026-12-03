// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// What the router side sends over the fabric from the port and watcher cores: the router's logits partials to their
// owner chips (RouterLogitsStream, fabric_port_sender) and the routing exchange's packets into the destination chips'
// DRAM slots (RoutingExchangeSend: fabric_port_sender's X directions, routing_exchange_y_sender's first Y direction,
// x_gather_watcher's second). Each one's args are read once in kernel_main (read_*_args) and the sends poll them.
#pragma once

#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "../../../common/kernels/moe_block_args.hpp"
#include "../../../common/kernels/tile_bytes.hpp"
#include "routing_accessors.hpp"
#include "head_shared_words.hpp"
#include "head_named_args.hpp"
#include "api/alignment.h"
// (no public device-side fabric API: the packet header's command types; the fabric's DRAM endpoint for its NoC)
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "head_route.hpp"

// ---- the routing exchange's parameters (the named args routing_exchange_*, head_router_program.cpp routing_args; the
// chip's own index is the per-chip define ROUTING_EXCHANGE_MY_CHIP: a read of the chip's block of the DRAM table) ----
namespace routing_exchange_params {
constexpr uint32_t num_chips = get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangeNumChips);
constexpr uint32_t planner_instances =
    get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangePlannerInstances);
constexpr uint32_t header_bytes = get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangeHeaderBytes);
constexpr uint32_t max_packet_payload_bytes =
    get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangeMaxPacketPayloadBytes);
// 1D (P1D_HEAD_DESIGN.md): X first, a relay on the turn chip's Y senders; the relay slots a parity
constexpr bool fabric_1d = get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangeFabric1d) != 0;
constexpr uint32_t relay_slots = get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangeRelaySlots);
}  // namespace routing_exchange_params

// 1D: a destination word of the send block (head_router_program.cpp ChipProgram::send_block): the hops along the
// sender's connection, and 1 + the relay slot on the turn chip (0: the destination itself, straight into its DRAM slot)
namespace routing_exchange_word {
FORCE_INLINE uint32_t hops(uint32_t word) { return word & 0xFFu; }
FORCE_INLINE uint32_t relay(uint32_t word) { return word >> 8; }
}  // namespace routing_exchange_word

// ---- the router's logits stream ----

// A port's logits block (head_gather_program.cpp ChipProgram::port_block): num_units, num_units x (unit word, mesh id),
// num_cores, num_cores x core NoC word, the 9 words from partials_address on, then the router iterations' 3 words.
// Read once in kernel_main (read_router_logits_stream_args).
struct RouterLogitsStreamArgs {
    uint32_t num_units;  // the owner chips of my direction
    // in place: per owner chip (its fabric chip id | my slot in its arrival zone << 16, its mesh id)
    volatile tt_l1_ptr uint32_t* units;
    uint32_t num_cores;                  // the router cores of my link
    volatile tt_l1_ptr uint32_t* cores;  // in place: per router core its NoC x | y << 8
    uint32_t partials_address;           // the partials' sub-block slots (fp32)
    uint32_t handoff_words_address;      // a sub-block's hand-off word: 16 B apart, unit-major
    uint32_t arrival_zone_address;       // the owner's router cores' arrival zone ("arr")
    uint32_t arrival_counter_address;    // their arrival counters: 16 B a slot
    uint32_t tiles_per_sub_block;        // a sub-block's fp32 tiles
    uint32_t fp32_tiles_per_packet;      // a packet's fp32 tiles
    uint32_t handoff_target;             // a sub-block's hand-off word when it is in
    uint32_t sub_block_slots;            // sub-block slots a unit: core i in slot i % slots, then core i + slots told
    uint32_t slot_free_address;          // a router core's slot-free word of this direction: 16 B a unit
    // (router iterations) my "rit" word (my count of the chip's router cores done at + 16), router core 0's NoC x | y
    // << 16, the router cores' counts an iteration (host: router_row_tiles_per_iteration)
    uint32_t iteration_word_address, router_core_0_noc, router_counts_per_iteration;

    bool active() const { return num_units > 0 && num_cores > 0; }
};
// (kernel_main) the block at arg `arg_index`, which it leaves past the block
FORCE_INLINE RouterLogitsStreamArgs read_router_logits_stream_args(uint32_t& arg_index) {
    RouterLogitsStreamArgs args;
    args.num_units = moe_block_args::arg(arg_index);
    args.units = moe_block_args::arg_pointer(arg_index + 1);
    arg_index += 1 + 2 * args.num_units;
    args.num_cores = moe_block_args::arg(arg_index);
    args.cores = moe_block_args::arg_pointer(arg_index + 1);
    arg_index += 1 + args.num_cores;
    args.partials_address = moe_block_args::arg(arg_index++);
    args.handoff_words_address = moe_block_args::arg(arg_index++);
    args.arrival_zone_address = moe_block_args::arg(arg_index++);
    args.arrival_counter_address = moe_block_args::arg(arg_index++);
    args.tiles_per_sub_block = moe_block_args::arg(arg_index++);
    args.fp32_tiles_per_packet = moe_block_args::arg(arg_index++);
    args.handoff_target = moe_block_args::arg(arg_index++);
    args.sub_block_slots = moe_block_args::arg(arg_index++);
    args.slot_free_address = moe_block_args::arg(arg_index++);
    args.iteration_word_address = moe_block_args::arg(arg_index++);
    args.router_core_0_noc = moe_block_args::arg(arg_index++);
    args.router_counts_per_iteration = moe_block_args::arg(arg_index++);
    return args;
}

// The stream's progress through a call: unit (an owner chip, multi-hop) by unit, core (of my link: its partial of that
// owner's rows) by core
struct RouterLogitsStream {
    const RouterLogitsStreamArgs& args;
    uint32_t unit = 0, core = 0;

    bool done() const { return unit >= args.num_units; }
    // send what is ready; blocking: until everything is sent
    template <typename Connection, typename Header>
    void poll(Connection& connection, Header header, bool blocking) {
        while (unit < args.num_units) {
            if (core >= args.num_cores) {
                ++unit;
                core = 0;
                continue;
            }
            const uint32_t unit_word = args.units[2 * unit], mesh_id = args.units[2 * unit + 1];
            const uint32_t unit_slot = moe_head_port_words::kLogitsUnitSlot.get(unit_word);  // (in its arrival zone)
            volatile tt_l1_ptr uint32_t* handoff = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                args.handoff_words_address + 16 * (unit * args.num_cores + core));
            invalidate_l1_cache();
            if (*handoff < args.handoff_target) {
                if (!blocking) {
                    return;
                }
                noc_semaphore_wait_min(handoff, args.handoff_target);
            }
            const uint32_t core_noc = args.cores[core], noc_x = moe_head_port_words::kNocX.get(core_noc),
                           noc_y = moe_head_port_words::kNocY.get(core_noc);
            const uint32_t tiles = args.tiles_per_sub_block, packet_tiles_max = args.fp32_tiles_per_packet;
            const uint32_t source_address =
                args.partials_address +
                ((unit * args.sub_block_slots + core % args.sub_block_slots) * tiles) * moe_block_tiles::kFp32TileBytes;
            const uint32_t destination_address =
                args.arrival_zone_address + unit_slot * tiles * moe_block_tiles::kFp32TileBytes;
            for (uint32_t first_tile = 0; first_tile < tiles; first_tile += packet_tiles_max) {
                const uint32_t packet_tiles =
                    tiles - first_tile < packet_tiles_max ? tiles - first_tile : packet_tiles_max;
                const uint64_t destination_noc_address =
                    get_noc_addr(noc_x, noc_y, destination_address + first_tile * moe_block_tiles::kFp32TileBytes);
                noc_async_writes_flushed();  // (the header's previous packet has left)
                // (1D: the unit's chip id field is the hops along my direction - head_route.hpp)
                moe_head_route::route(
                    header,
                    static_cast<uint16_t>(moe_head_port_words::kLogitsUnitChipId.get(unit_word)),
                    static_cast<uint16_t>(mesh_id),
                    moe_head_port_words::kLogitsUnitChipId.get(unit_word));
                if (first_tile + packet_tiles_max >= tiles) {
                    header->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            destination_noc_address,
                            get_noc_addr(noc_x, noc_y, args.arrival_counter_address + 16 * unit_slot),
                            1,
                            true},
                        packet_tiles * moe_block_tiles::kFp32TileBytes);
                } else {
                    header->to_noc_unicast_write(
                        tt::tt_fabric::NocUnicastCommandHeader{destination_noc_address},
                        packet_tiles * moe_block_tiles::kFp32TileBytes);
                }
                connection.wait_for_empty_write_slot();
                connection.send_current_slot_non_blocking(
                    source_address + first_tile * moe_block_tiles::kFp32TileBytes,
                    packet_tiles * moe_block_tiles::kFp32TileBytes,
                    reinterpret_cast<uint32_t>(header));
            }
            if (core + args.sub_block_slots < args.num_cores) {  // (the slot's next core may write it once it left)
                noc_async_writes_flushed();
                const uint32_t next_core_noc = args.cores[core + args.sub_block_slots];
                noc_semaphore_inc(
                    get_noc_addr(
                        moe_head_port_words::kNocX.get(next_core_noc),
                        moe_head_port_words::kNocY.get(next_core_noc),
                        args.slot_free_address + 16 * unit),
                    1);
            }
            ++core;
        }
    }
    void rearm() {
        for (uint32_t word = 0; word < args.num_units * args.num_cores; ++word) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.handoff_words_address + 16 * word) = 0;
        }
    }
    // the next router iteration's sub-blocks (its slots and words reused: the matmul cores write them only once router
    // core 0 told them go, past this iteration's count of mine)
    void next_iteration() {
        rearm();
        unit = 0;
        core = 0;
    }
};

// ---- the routing exchange's send ----

// A routing exchange send block (head_router_program.cpp ChipProgram::send_block): num_destinations (0: nothing to send
// - the block is this one word), then the 11 words from num_remote on, then a fabric chip id a destination (1D: a
// routing_exchange_word a destination), then (1D only) the relay's 3 words. Read once in kernel_main
// (read_routing_exchange_send_args).
struct RoutingExchangeSendArgs {
    uint32_t num_destinations;
    uint32_t num_remote;                 // the destinations sent over the fabric; the rest (the last) is my own chip
    uint32_t packets_address;            // the destinations' packets in L1, slot_bytes apart
    uint32_t slot_bytes;                 // a DRAM slot's (and an L1 packet's) capacity
    uint32_t slots_address;              // the DRAM slots tensor
    uint32_t arrival_counter_0_address;  // planner core 0's arrival counters: a call of parity 0
    uint32_t arrival_counter_1_address;  // ... of parity 1
    uint32_t planner_core_noc_x, planner_core_noc_y;  // planner core 0
    uint32_t calls_address;  // my call counter (every port and planner core counts its calls: they stay in step)
    uint32_t ready_address;  // the planner instances' "ready" count
    uint32_t mesh_id;        // my mesh id (every destination's)
    // in place: [num_destinations] (my own: 0) - 2D the fabric chip id, 1D a routing_exchange_word
    volatile tt_l1_ptr uint32_t* destination_chip_ids;
    // 1D only: the turn chips' relay - their watcher core (NoC x | y << 16; the same on every chip), its relay slots'
    // base (parity p, slot g at + (p relay_slots + g) slot_bytes) and its arrival flags' (16 B a slot, same index)
    uint32_t relay_core_noc, relay_landing_address, relay_flags_address;
};
// (kernel_main) the block at arg `arg_index`, which it leaves past the block
FORCE_INLINE RoutingExchangeSendArgs read_routing_exchange_send_args(uint32_t& arg_index) {
    RoutingExchangeSendArgs args{};
    args.num_destinations = moe_block_args::arg(arg_index++);
    if (args.num_destinations == 0) {
        return args;
    }
    args.num_remote = moe_block_args::arg(arg_index++);
    args.packets_address = moe_block_args::arg(arg_index++);
    args.slot_bytes = moe_block_args::arg(arg_index++);
    args.slots_address = moe_block_args::arg(arg_index++);
    args.arrival_counter_0_address = moe_block_args::arg(arg_index++);
    args.arrival_counter_1_address = moe_block_args::arg(arg_index++);
    args.planner_core_noc_x = moe_block_args::arg(arg_index++);
    args.planner_core_noc_y = moe_block_args::arg(arg_index++);
    args.calls_address = moe_block_args::arg(arg_index++);
    args.ready_address = moe_block_args::arg(arg_index++);
    args.mesh_id = moe_block_args::arg(arg_index++);
    args.destination_chip_ids = moe_block_args::arg_pointer(arg_index);
    arg_index += args.num_destinations;
    if constexpr (routing_exchange_params::fabric_1d) {
        args.relay_core_noc = moe_block_args::arg(arg_index++);
        args.relay_landing_address = moe_block_args::arg(arg_index++);
        args.relay_flags_address = moe_block_args::arg(arg_index++);
    }
    return args;
}

// one packet over the fabric: `bytes` from L1 at `source_address` into `destination_noc_address` on the routed chip,
// max_packet_payload_bytes at a time, the last a fused increment of `arrival_noc_address` there. 2D: routed by node
// (the fabric routes every hop, its turn included); 1D: `hops` along the connection's line (one axis).
template <typename Connection, typename Header>
FORCE_INLINE void routing_exchange_send_packet(
    Connection& connection,
    Header header,
    uint32_t source_address,
    uint32_t bytes,
    uint32_t chip_id,
    uint32_t mesh_id,
    uint32_t hops,
    uint64_t destination_noc_address,
    uint64_t arrival_noc_address,
    uint32_t max_packet_payload_bytes) {
    for (uint32_t offset = 0; offset < bytes; offset += max_packet_payload_bytes) {
        const uint32_t packet_bytes =
            bytes - offset < max_packet_payload_bytes ? bytes - offset : max_packet_payload_bytes;
        noc_async_writes_flushed();  // (the header's previous packet has left)
        moe_head_route::route(header, static_cast<uint16_t>(chip_id), static_cast<uint16_t>(mesh_id), hops);
        if (offset + packet_bytes >= bytes) {
            header->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    destination_noc_address + offset, arrival_noc_address, 1, true},
                packet_bytes);
        } else {
            header->to_noc_unicast_write(
                tt::tt_fabric::NocUnicastCommandHeader{destination_noc_address + offset}, packet_bytes);
        }
        connection.wait_for_empty_write_slot();
        connection.send_current_slot_non_blocking(
            source_address + offset, packet_bytes, reinterpret_cast<uint32_t>(header));
    }
}

// the destination's DRAM slot page parity N + source chip, resolved for the fabric router's NoC (it writes on NOC1:
// SYS-1419), and its arrival counter (by parity) on planner core 0
FORCE_INLINE uint64_t routing_exchange_slot_noc_address(
    const RoutingExchangeSendArgs& args, uint32_t parity, uint32_t source_chip, uint32_t num_chips) {
    return tt::tt_fabric::linear::addrgen_detail::get_noc_address(
        TensorAccessor(routing_accessors::slots, args.slots_address, args.slot_bytes),
        parity * num_chips + source_chip);
}
FORCE_INLINE uint64_t routing_exchange_arrival_noc_address(const RoutingExchangeSendArgs& args, uint32_t parity) {
    return get_noc_addr(
        args.planner_core_noc_x,
        args.planner_core_noc_y,
        parity ? args.arrival_counter_1_address : args.arrival_counter_0_address);
}

// one packet straight to its destination: into the destination's DRAM slot page parity N + source chip, the last
// fabric packet a fused increment of its arrival counter (by parity) on planner core 0. 2D: the fabric routes every
// hop (Y then X, its turn included), no relay on the way: a packet's parity is always its sender's own call count.
// 1D: one axis, `hops` (the 2-leg packets go through routing_exchange_to_relay).
template <typename Connection, typename Header>
FORCE_INLINE void routing_exchange_hop(
    Connection& connection,
    Header header,
    const RoutingExchangeSendArgs& args,
    uint32_t source_address,
    uint32_t bytes,
    uint32_t chip_id,
    uint32_t hops,
    uint32_t parity,
    uint32_t source_chip,
    uint32_t num_chips,
    uint32_t max_packet_payload_bytes) {
    routing_exchange_send_packet(
        connection,
        header,
        source_address,
        bytes,
        chip_id,
        args.mesh_id,
        hops,
        routing_exchange_slot_noc_address(args, parity, source_chip, num_chips),
        routing_exchange_arrival_noc_address(args, parity),
        max_packet_payload_bytes);
}
// a packet's bytes: its header, then a word a routed token of each planner instance (their counts: its first words)
FORCE_INLINE uint32_t
routing_exchange_bytes(uint32_t packet_address, uint32_t planner_instances, uint32_t header_bytes) {
    const uint32_t* instance_counts = reinterpret_cast<const uint32_t*>(packet_address);
    uint32_t tokens = 0;
    for (uint32_t instance = 0; instance < planner_instances; ++instance) {
        tokens += instance_counts[instance];
    }
    return align(header_bytes + 4 * tokens, moe_head_alignment::kAlignBytes);
}
// (1D) the relay slot g of parity `parity`: its landing L1 address and its arrival flag's, on the turn chip's watcher
FORCE_INLINE uint32_t routing_exchange_relay_landing(const RoutingExchangeSendArgs& args, uint32_t parity, uint32_t g) {
    return args.relay_landing_address + (parity * routing_exchange_params::relay_slots + g) * args.slot_bytes;
}
FORCE_INLINE uint32_t routing_exchange_relay_flag(const RoutingExchangeSendArgs& args, uint32_t parity, uint32_t g) {
    return args.relay_flags_address + (parity * routing_exchange_params::relay_slots + g) * 16;
}
// The send's progress through a call: once the planner instances are ready, every destination's packet at once
struct RoutingExchangeSend {
    const RoutingExchangeSendArgs& args;
    uint32_t done = args.num_destinations == 0 ? 1 : 0;
    uint32_t parity = 0;  // (the call's, once sent: the relay forwards with it)

    template <typename Connection, typename Header>
    void poll(Connection& connection, Header header, bool blocking, uint32_t my_chip) {
        namespace exchange = routing_exchange_params;
        if (done) {
            return;
        }
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.ready_address);
        invalidate_l1_cache();
        if (*ready < exchange::planner_instances) {
            if (!blocking) {
                return;
            }
            noc_semaphore_wait_min(ready, exchange::planner_instances);
        }
        DeviceZoneScopedN("SE-RASEND");
        noc_semaphore_inc(get_noc_addr(args.ready_address), 0u - exchange::planner_instances);
        noc_async_atomic_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* calls = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.calls_address);
        parity = calls[0] & 1;  // (every port core and planner core counts its calls: in step)
        calls[0] = calls[0] + 1;
        for (uint32_t destination = 0; destination < args.num_destinations; ++destination) {
            const uint32_t packet_address = args.packets_address + destination * args.slot_bytes;
            // (the per-expert totals: the planners' - the destination's owner instance wrote them into the header)
            reinterpret_cast<uint32_t*>(packet_address)[14] = parity;   // (the call's parity and the source: a hang
            reinterpret_cast<uint32_t*>(packet_address)[15] = my_chip;  // dump reads them; 1D: the relay too)
            const uint32_t bytes =
                routing_exchange_bytes(packet_address, exchange::planner_instances, exchange::header_bytes);
            if (destination < args.num_remote) {
                const uint32_t word = args.destination_chip_ids[destination];
                if constexpr (exchange::fabric_1d) {
                    const uint32_t relay = routing_exchange_word::relay(word);
                    if (relay) {  // (2 legs: the X leg into the turn chip's relay slot relay - 1, its flag + 1)
                        const uint32_t relay_noc_x = args.relay_core_noc & 0xFFFFu,
                                       relay_noc_y = args.relay_core_noc >> 16;
                        routing_exchange_send_packet(
                            connection,
                            header,
                            packet_address,
                            bytes,
                            0,
                            args.mesh_id,
                            routing_exchange_word::hops(word),
                            get_noc_addr(
                                relay_noc_x, relay_noc_y, routing_exchange_relay_landing(args, parity, relay - 1)),
                            get_noc_addr(
                                relay_noc_x, relay_noc_y, routing_exchange_relay_flag(args, parity, relay - 1)),
                            exchange::max_packet_payload_bytes);
                        continue;
                    }
                }
                routing_exchange_hop(
                    connection,
                    header,
                    args,
                    packet_address,
                    bytes,
                    word,
                    exchange::fabric_1d ? routing_exchange_word::hops(word) : 0,
                    parity,
                    my_chip,
                    exchange::num_chips,
                    exchange::max_packet_payload_bytes);
            } else {  // (SELF: my own chip's packet)
                noc_async_write(
                    packet_address,
                    TensorAccessor(routing_accessors::slots, args.slots_address, args.slot_bytes)
                        .get_noc_addr(parity * exchange::num_chips + my_chip),
                    bytes);
                noc_async_write_barrier();
                noc_semaphore_inc(
                    get_noc_addr(
                        args.planner_core_noc_x,
                        args.planner_core_noc_y,
                        parity ? args.arrival_counter_1_address : args.arrival_counter_0_address),
                    1);
            }
        }
        noc_async_writes_flushed();
        done = 1;
    }
};

// ---- (1D) the routing exchange's relay: the Y leg of the 2-leg packets ----

// A Y sender's relay block (head_gather_program.cpp ChipProgram::relay_block), after its y args: num_slots, the first
// slot's index g0 (the chip's relay slots: its first Y direction's, then its second's), then a word a slot: the hops
// of its destination row along this sender's direction. Read once in kernel_main (read_routing_exchange_relay_args).
// The landing / flag bases are the send block's (the relay core is this chip's watcher: the same addresses).
struct RoutingExchangeRelayArgs {
    uint32_t num_slots;
    uint32_t first_slot;
    volatile tt_l1_ptr uint32_t* hops;  // in place: [num_slots]
};
FORCE_INLINE RoutingExchangeRelayArgs read_routing_exchange_relay_args(uint32_t& arg_index) {
    RoutingExchangeRelayArgs args{};
    args.num_slots = moe_block_args::arg(arg_index++);
    args.first_slot = moe_block_args::arg(arg_index++);
    args.hops = moe_block_args::arg_pointer(arg_index);
    arg_index += args.num_slots;
    return args;
}

// The relay's call: once my own packets are sent (RoutingExchangeSend done - its parity is the call's), every slot of
// mine as its packet lands (its flag, any order): the packet's own words [14] parity / [15] source say where it goes -
// the destination's DRAM slot page parity N + source, the fused + 1 on its planner core 0 (by parity), exactly as the
// source would have sent it straight. The flag is cleared once the packet left (a slot is reused two calls on: the
// source's call k + 2 needs my call k + 1 packet, sent only after this call's relays - P1D_HEAD_DESIGN.md 1).
template <typename Connection, typename Header>
FORCE_INLINE void routing_exchange_relay(
    Connection& connection,
    Header header,
    const RoutingExchangeSendArgs& send,
    const RoutingExchangeRelayArgs& relay,
    uint32_t parity) {
    namespace exchange = routing_exchange_params;
    if constexpr (exchange::fabric_1d) {
        if (relay.num_slots == 0) {
            return;
        }
        DeviceZoneScopedN("SE-RELAY");
        constexpr uint32_t kMaxRelaySlots = 64;
        bool sent[kMaxRelaySlots];
        for (uint32_t slot = 0; slot < relay.num_slots; ++slot) {
            sent[slot] = false;
        }
        uint32_t remaining = relay.num_slots;
        while (remaining) {
            invalidate_l1_cache();
            for (uint32_t slot = 0; slot < relay.num_slots; ++slot) {
                if (sent[slot]) {
                    continue;
                }
                const uint32_t g = relay.first_slot + slot;
                volatile tt_l1_ptr uint32_t* flag =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(routing_exchange_relay_flag(send, parity, g));
                if (*flag == 0) {
                    continue;
                }
                const uint32_t packet_address = routing_exchange_relay_landing(send, parity, g);
                const volatile tt_l1_ptr uint32_t* packet =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packet_address);
                const uint32_t packet_parity = packet[14], source_chip = packet[15];
                const uint32_t bytes =
                    routing_exchange_bytes(packet_address, exchange::planner_instances, exchange::header_bytes);
                routing_exchange_hop(
                    connection,
                    header,
                    send,
                    packet_address,
                    bytes,
                    0,
                    relay.hops[slot],
                    packet_parity,
                    source_chip,
                    exchange::num_chips,
                    exchange::max_packet_payload_bytes);
                sent[slot] = true;
                --remaining;
            }
        }
        noc_async_writes_flushed();
        for (uint32_t slot = 0; slot < relay.num_slots; ++slot) {  // (re-arm: the slots' packets have left)
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                routing_exchange_relay_flag(send, parity, relay.first_slot + slot)) = 0;
        }
    }
}
