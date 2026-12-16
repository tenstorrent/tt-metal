// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// What the router side sends over the fabric from the port and watcher cores: the router's logits partials to their
// owner chips (RouterLogitsStream, fabric_port_sender) and the routing exchange's packets into the destination chips'
// DRAM slots (RoutingExchangeSend: fabric_port_sender's X directions, routing_exchange_y_sender's first Y direction,
// x_gather_watcher's second). Each one's args are read once in kernel_main (read_*_args) and the sends poll them.
#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/routing_accessors.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_shared_words.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_named_args.hpp"
#include "api/alignment.h"
// (no public device-side fabric API: the packet header's command types; the fabric's DRAM endpoint for its NoC)
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"

// ---- the routing exchange's parameters (the named args routing_exchange_*, head_router_program.cpp routing_args; the
// chip's own index is the per-chip define ROUTING_EXCHANGE_MY_CHIP: a read of the chip's block of the DRAM table) ----
namespace routing_exchange_params {
constexpr uint32_t num_chips = get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangeNumChips);
constexpr uint32_t planner_instances =
    get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangePlannerInstances);
constexpr uint32_t header_bytes = get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangeHeaderBytes);
constexpr uint32_t max_packet_payload_bytes =
    get_named_compile_time_arg_val(moe_head_named_args::kRoutingExchangeMaxPacketPayloadBytes);
}  // namespace routing_exchange_params

// ---- the router's logits stream ----

// A port's logits block (head_gather_program.cpp ChipProgram::port_block): num_units, num_units x (unit word, mesh id),
// num_slots, num_slots x destination and core NoC word, the 8 words from partials_address on, then the router
// iterations' 3 words. Read once in kernel_main (read_router_logits_stream_args).
struct RouterLogitsStreamArgs {
    uint32_t num_units;  // the owner chips of my direction
    // in place: per owner chip (its fabric chip id | my slot in its arrival zone << 16, its mesh id)
    volatile tt_l1_ptr uint32_t* units;
    uint32_t num_slots;                  // the rows assigned to this link
    volatile tt_l1_ptr uint32_t* slots;  // destination index and router core NoC coordinates
    uint32_t partials_address;           // the partials' sub-block slots (fp32)
    uint32_t handoff_words_address;      // a sub-block's hand-off word: 16 B apart, unit-major
    uint32_t arrival_zone_address;       // the owner's router cores' arrival zone ("arr")
    uint32_t arrival_counter_address;    // their arrival counters: 16 B a slot
    uint32_t tiles_per_sub_block;        // a sub-block's fp32 tiles
    uint32_t packet_bytes;               // a packet's payload: the fabric's, 64 B aligned (a sub-block's bytes split)
    uint32_t handoff_target;             // a sub-block's hand-off word when it is in
    uint32_t first_bank_slots;           // number of entries in the first iteration's bank
    // (router iterations) my "rit" word (my count of the chip's router cores done at + 16), router core 0's NoC x | y
    // << 16, the router cores' counts an iteration (host: router_row_tiles_per_iteration)
    uint32_t iteration_word_address, router_core_0_noc, router_counts_per_iteration;

    bool active() const { return num_units > 0 && num_slots > 0; }
};
// (kernel_main) the block at arg `arg_index`, which it leaves past the block
FORCE_INLINE RouterLogitsStreamArgs read_router_logits_stream_args(uint32_t& arg_index) {
    RouterLogitsStreamArgs args;
    args.num_units = moe_block_args::arg(arg_index);
    args.units = moe_block_args::arg_pointer(arg_index + 1);
    arg_index += 1 + 2 * args.num_units;
    args.num_slots = moe_block_args::arg(arg_index);
    args.slots = moe_block_args::arg_pointer(arg_index + 1);
    arg_index += 1 + args.num_slots;
    args.partials_address = moe_block_args::arg(arg_index++);
    args.handoff_words_address = moe_block_args::arg(arg_index++);
    args.arrival_zone_address = moe_block_args::arg(arg_index++);
    args.arrival_counter_address = moe_block_args::arg(arg_index++);
    args.tiles_per_sub_block = moe_block_args::arg(arg_index++);
    args.packet_bytes = moe_block_args::arg(arg_index++);
    args.handoff_target = moe_block_args::arg(arg_index++);
    args.first_bank_slots = moe_block_args::arg(arg_index++);
    args.iteration_word_address = moe_block_args::arg(arg_index++);
    args.router_core_0_noc = moe_block_args::arg(arg_index++);
    args.router_counts_per_iteration = moe_block_args::arg(arg_index++);
    return args;
}

// Each bank is a contiguous range of slots, grouped by destination.
// A split bank sends every slot's prefix before returning to the first slot for the tails.
// All phases use the original slot addresses and finish with a fused increment.
template <uint32_t prefix_tiles, bool yield_after_prefix = false, uint32_t prefix_parts = 1>
struct RouterLogitsStream {
    static_assert(prefix_tiles % prefix_parts == 0);
    const RouterLogitsStreamArgs& args;
    uint32_t begin = 0, slot = 0, end = args.first_bank_slots;
    uint32_t part = 0;
    uint32_t routed_unit = 0xFFFFFFFFu;  // (the unit the header is routed to: a route a unit, not a packet)

    // the header was routed elsewhere (tell_started): route it again at the next packet
    void forget_route() { routed_unit = 0xFFFFFFFFu; }
    bool done() const { return slot == end; }
    // send what is ready; blocking: until everything is sent
    template <typename Connection, typename Header>
    void poll(Connection& connection, Header header, bool blocking) {
        while (!done()) {
            const uint32_t core_noc = args.slots[slot];
            const uint32_t unit = moe_head_port_words::kLogitsDestination.get(core_noc);
            const uint32_t unit_word = args.units[2 * unit], mesh_id = args.units[2 * unit + 1];
            const uint32_t unit_slot = moe_head_port_words::kLogitsUnitSlot.get(unit_word);  // (in its arrival zone)
            volatile tt_l1_ptr uint32_t* handoff =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.handoff_words_address + 16 * slot);
            invalidate_l1_cache();
            if (*handoff < args.handoff_target) {
                if (!blocking) {
                    return;
                }
                noc_semaphore_wait_min(handoff, args.handoff_target);
            }
            const uint32_t noc_x = moe_head_port_words::kNocX.get(core_noc),
                           noc_y = moe_head_port_words::kNocY.get(core_noc);
            // (a sub-block is contiguous at both ends: split into whole payloads, not whole tiles - at a 6 KB payload
            // a tile a packet would leave a third of each empty)
            const uint32_t sub_block_bytes = args.tiles_per_sub_block * moe_block_tiles::kFp32TileBytes;
            const uint32_t source_address = args.partials_address + slot * sub_block_bytes;
            const uint32_t destination_address = args.arrival_zone_address + unit_slot * sub_block_bytes;
            constexpr uint32_t prefix_bytes = prefix_tiles / prefix_parts * moe_block_tiles::kFp32TileBytes;
            const uint32_t limit = prefix_bytes && part < prefix_parts ? (part + 1) * prefix_bytes : sub_block_bytes;
            for (uint32_t offset = part * prefix_bytes; offset < limit; offset += args.packet_bytes) {
                const uint32_t bytes = std::min(limit - offset, args.packet_bytes);
                const uint64_t destination_noc_address = get_noc_addr(noc_x, noc_y, destination_address + offset);
                noc_async_writes_flushed();  // (the header's previous packet has left)
                if (routed_unit != unit) {
                    (void)fabric_set_unicast_route(
                        header,
                        static_cast<uint16_t>(moe_head_port_words::kLogitsUnitChipId.get(unit_word)),
                        static_cast<uint16_t>(mesh_id));
                    routed_unit = unit;
                }
                if (offset + bytes == limit) {
                    header->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            destination_noc_address,
                            get_noc_addr(noc_x, noc_y, args.arrival_counter_address + 16 * unit_slot),
                            1,
                            true},
                        bytes);
                } else {
                    header->to_noc_unicast_write(
                        tt::tt_fabric::NocUnicastCommandHeader{destination_noc_address}, bytes);
                }
                connection.wait_for_empty_write_slot();
                connection.send_current_slot_non_blocking(
                    source_address + offset, bytes, reinterpret_cast<uint32_t>(header));
            }
            ++slot;
            if (prefix_tiles && slot == end && part < prefix_parts) {
                ++part;
                slot = begin;
                if (yield_after_prefix && !blocking) {
                    return;
                }
            }
        }
    }
    void rearm() {
        for (uint32_t word = begin; word < end; ++word) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.handoff_words_address + 16 * word) = 0;
        }
    }
    // Each bank is unit-major. With a single bank, wait for the engine
    // credit protocol to refill the same slots on every iteration.
    void next_iteration() {
        part = 0;
        rearm();
        if (args.first_bank_slots < args.num_slots) {
            begin = end;
            end = args.num_slots;
        }
        slot = begin;
    }
};

// ---- the routing exchange's send ----

// A routing exchange send block (head_router_program.cpp ChipProgram::send_block): num_destinations (0: nothing to send
// - the block is this one word), then the 11 words from num_remote on, then a fabric chip id a destination. Read once
// in kernel_main (read_routing_exchange_send_args).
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
    volatile tt_l1_ptr uint32_t* destination_chip_ids;  // in place: [num_destinations] (my own: 0)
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
    return args;
}

// one packet straight to its destination, the fabric routing every hop (Y then X, its turn included): into the
// destination's DRAM slot page parity N + source chip, max_packet_payload_bytes at a time, the last a fused
// increment of its arrival counter (by parity) on planner core 0. No relay on the way: no chip re-reads and re-sends
// another chip's packet, so a packet's parity is always its sender's own call count.
template <typename Connection, typename Header>
FORCE_INLINE void routing_exchange_hop(
    Connection& connection,
    Header header,
    const RoutingExchangeSendArgs& args,
    uint32_t source_address,
    uint32_t bytes,
    uint32_t chip_id,
    uint32_t parity,
    uint32_t source_chip,
    uint32_t num_chips,
    uint32_t max_packet_payload_bytes) {
    // fabric router writes on NOC1: resolve the DRAM endpoint for its NoC (SYS-1419)
    const uint64_t destination_noc_address = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
        TensorAccessor(routing_accessors::slots, args.slots_address, args.slot_bytes),
        parity * num_chips + source_chip);
    const uint64_t arrival_counter_noc_address = get_noc_addr(
        args.planner_core_noc_x,
        args.planner_core_noc_y,
        parity ? args.arrival_counter_1_address : args.arrival_counter_0_address);
    for (uint32_t offset = 0; offset < bytes; offset += max_packet_payload_bytes) {
        const uint32_t packet_bytes =
            bytes - offset < max_packet_payload_bytes ? bytes - offset : max_packet_payload_bytes;
        noc_async_writes_flushed();  // (the header's previous packet has left)
        (void)fabric_set_unicast_route(header, static_cast<uint16_t>(chip_id), static_cast<uint16_t>(args.mesh_id));
        if (offset + packet_bytes >= bytes) {
            header->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    destination_noc_address + offset, arrival_counter_noc_address, 1, true},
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
// The send's progress through a call: once the planner instances are ready, every destination's packet at once
struct RoutingExchangeSend {
    const RoutingExchangeSendArgs& args;
    uint32_t done = args.num_destinations == 0 ? 1 : 0;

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
        const uint32_t parity = calls[0] & 1;  // (every port core and planner core counts its calls: in step)
        calls[0] = calls[0] + 1;
        for (uint32_t destination = 0; destination < args.num_destinations; ++destination) {
            const uint32_t packet_address = args.packets_address + destination * args.slot_bytes;
            // A barrier still needs the same ordered fabric delivery and arrival increment.
            // Clear the control line so a reused slot cannot expose the preceding payload.
            constexpr uint32_t control_bytes = moe_head_alignment::kAlignBytes;
            constexpr uint32_t control_words = control_bytes / sizeof(uint32_t);
            auto* control = reinterpret_cast<uint32_t*>(packet_address);
            uint32_t bytes = control_bytes;
            if (routing_exchange::barrier_only()) {
                for (uint32_t i = 0; i < control_words - 2; ++i) {
                    control[i] = 0;
                }
            } else {
                bytes = routing_exchange_bytes(packet_address, exchange::planner_instances, exchange::header_bytes);
            }
            control[control_words - 2] = parity;  // The final two words identify the packet in a hang dump.
            control[control_words - 1] = my_chip;
            if (destination < args.num_remote) {
                routing_exchange_hop(
                    connection,
                    header,
                    args,
                    packet_address,
                    bytes,
                    args.destination_chip_ids[destination],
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
