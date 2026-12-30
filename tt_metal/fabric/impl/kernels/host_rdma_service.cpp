// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host RDMA service: carries posted writes from this chip's memory to other chips, over the fabric.
//
// A channel is a queue of requests that all leave through one router. A direction is the channels whose routers face
// the same way. A packet waits in a slot of this core's L1, header and data, from the start of its read until its write
// to the router has left L1.
//
// Directions take turns, and so do the channels within one. A channel sends one packet and starts one. Slots stay with
// the direction whose route they hold. The slots are shared out evenly: each busy direction has a share of them, and so
// does each busy channel.
//
// The rules, and where each one lives:
//   1. Directions with work take turns, and within one its channels with
//      work do.                                                      serve(), join_turns(), leave_turns()
//   2. A visit sends, then starts, at most one packet each.          serve(), send_packet(), start_packet()
//   3. A sent slot goes back to its direction; the next start there
//      takes the one released longest ago, whose route is likely
//      right already.                                                serve(), take_slot(), start_packet()
//   4. While that slot is still leaving L1, the visit skips the
//      start.                                                        take_slot(), borrow_slot()
//   5. A direction short of slots borrows a released one from the
//      direction that has most beyond its share. For a channel that
//      holds none it may be one of the lender's own share.           take_slot(), borrow_slot()
//   6. A channel starts only while it holds fewer slots than its
//      share. It may hold more for a while after shares have shrunk. serve(), share_out()
//   7. Reads ahead of the router's room are limited.                 serve(), Channel::within_read_ahead()
//   8. The shares are set when a channel gets work or runs out of
//      it.                                                           share_out()
//   9. A channel that holds nothing and is refused a slot many times
//      in a row gets priority: no other starts until it has had a
//      slot, or the channels with work change.                       refuse(), run()
//
// A load from L1 or from a NoC register takes about eight cycles, but loads issued one after another overlap. So the
// code below often loads all it needs before it uses any of it.

#include <cstddef>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace tt::tt_fabric::host_rdma::service {

namespace abi = service_abi;
using Header = PACKET_HEADER_TYPE;

// ---------------------------------------------------------------- Limits

// Transaction ID 0 is everybody else's: credits and connection handshakes. A slot has one of the others.
constexpr uint32_t MAX_SLOTS = abi::WINDOW;
static_assert(MAX_SLOTS <= NOC_MAX_TRANSACTION_ID);

// How many routes are kept ready. A slot that last went to another chip needs its route replaced, and copying one is
// much cheaper than expanding it from the routing table.
constexpr uint32_t CACHED_ROUTES = 16;

// Visits between two looks at the host. A channel that gets work waits at most this long, and a look costs about as
// much as half a packet.
constexpr uint32_t VISITS_PER_LOOK = 16;

// Rule 9: how often in a row a channel is refused a slot before it gets priority. It can be shut out for good when the
// others' shares, rounded up, cover all the slots. But priority stops all other starts, so this is far more than the
// few refusals while slots are still leaving L1, and more than the MAX_CHANNELS rounds at most between two visits to a
// channel, so that no other gets priority twice in that time.
constexpr uint32_t REFUSALS_BEFORE_PRIORITY = abi::MAX_CHANNELS * abi::MAX_CHANNELS;

// ---------------------------------------------------------------- The NoC

// Each kind of command has a buffer of its own. Opening and closing a connection use only READ_BUF and write_cmd_buf.
constexpr uint8_t READ_BUF = read_cmd_buf;
constexpr uint8_t PACKET_BUF = write_reg_cmd_buf;
constexpr uint8_t CREDIT_BUF = write_at_cmd_buf;

static_assert(noc_mode == DM_DEDICATED_NOC, "settle() takes the NoC's counts for this core's own");
// Requests hold cores as noc_core() packs them, and they go into NoC registers unconverted. The client cannot use the
// HAL's encoding, as it may run without a Metal device.
static_assert(abi::noc_core(1, 2) == NOC_XY_ENCODING(1, 2));

// The connection to a router. It knows how many packets were sent, and the router slot the next one goes to.
using Router = WorkerToFabricEdmSenderBase</*stream register credits*/ false, 0, 0, PACKET_BUF, CREDIT_BUF>;

namespace noc {

// The transaction IDs last issued on READ_BUF and on PACKET_BUF. An ID's status is not valid until the buffer has been
// found free after its command. For all but the last command it has been: the next one waited for that.
uint8_t last_read_id;
uint8_t last_packet_id;

// Whether the data of the read on `id` is in L1. `send_bufs_free`: whether the two buffers of a send are free.
FORCE_INLINE bool read_landed(uint8_t id, Router::SendCmdBufsStatus& send_bufs_free) {
    if (id == last_read_id && !noc_cmd_buf_ready(noc_index, READ_BUF)) {
        return false;
    }
    const bool landed = ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
    send_bufs_free = {noc_cmd_buf_ready(noc_index, PACKET_BUF), noc_cmd_buf_ready(noc_index, CREDIT_BUF)};
    return landed;
}

// Whether the packet sent on `id` has left L1. If so, READ_BUF is free on return.
FORCE_INLINE bool write_departed(uint8_t id) {
    if (id == last_packet_id && !noc_cmd_buf_ready(noc_index, PACKET_BUF)) {
        return false;
    }
    const bool departed = ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, id);  // counts posted ones too
    bool read_buf_free = noc_cmd_buf_ready(noc_index, READ_BUF);
    if (!departed) {
        return false;
    }
    while (!read_buf_free) {
        read_buf_free = noc_cmd_buf_ready(noc_index, READ_BUF);
    }
    return true;
}

// READ_BUF must be free: see write_departed(). Leaves the NoC's software counts alone, as send_packet() does: see
// settle().
FORCE_INLINE void start_read(
    uint8_t id, uint32_t source_core, uint32_t source_addr, uint32_t dest_addr, uint32_t bytes) {
    ASSERT(bytes <= NOC_MAX_BURST_SIZE);
    noc_cmd_buf_set_targ_addr_coordinate(noc_index, READ_BUF, source_core);
    ncrisc_noc_set_transaction_id</*skip_cmdbuf_chk=*/true>(noc_index, READ_BUF, id);
    DEBUG_SANITIZE_NOC_READ_TRANSACTION_WITH_ADDR_STATE(noc_index, source_addr, dest_addr, bytes);
    ncrisc_noc_read_with_state<noc_mode, /*inc_num_issued=*/false, /*one_packet=*/false, /*skip_cmdbuf_chk=*/true>(
        noc_index, READ_BUF, source_addr, dest_addr, bytes);
    last_read_id = id;
}

// Waits until nothing of this core's is in flight, which needs no router to make room, and sets the NoC's software
// counts, which packets do not keep, from the hardware's. Needed before a connection opens or closes, whose barriers
// compare the two, and before the kernel ends: the firmware then checks the counts, and that the transaction IDs are 0.
// The hardware count behind the read check also holds the writes not yet acknowledged.
void settle() {
    for (const uint8_t cmd_buf : {READ_BUF, PACKET_BUF, CREDIT_BUF}) {
        ncrisc_noc_set_transaction_id(noc_index, cmd_buf, 0);  // waits until the buffer has accepted its last command
    }
    for (uint32_t id = 0; id <= MAX_SLOTS; ++id) {
        while (!ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, id) ||
               !ncrisc_noc_read_with_transaction_id_flushed(noc_index, id)) {
        }
    }
    noc_local_state_init(noc_index);
}

}  // namespace noc

// ---------------------------------------------------------------- Slots

constexpr uint32_t HEADER_BYTES = sizeof(Header);
constexpr uint32_t NO_NODE = 0xFFFFFFFF;

// Room for one packet, on its own transaction ID.
struct Slot {
    volatile tt_l1_ptr Header* header;  // the data follows it
    uint32_t node;                      // the chip whose route the header holds, as abi::fabric_node
    uint16_t packet_bytes;              // header included
    uint8_t transaction_id;
    bool ends_request;  // once it is sent, its request is consumed

    uint32_t data_addr() const { return reinterpret_cast<uint32_t>(header) + HEADER_BYTES; }
};

// The host sizes a slot so that its data can start at the alignment a read from DRAM needs.
constexpr uint32_t HEADER_OFFSET =
    (NOC_DRAM_READ_ALIGNMENT_BYTES - HEADER_BYTES % NOC_DRAM_READ_ALIGNMENT_BYTES) % NOC_DRAM_READ_ALIGNMENT_BYTES;

// Slots by number. A slot is always in one ring: its channel's while it holds a packet, then its direction's.
struct SlotRing {
    static constexpr uint32_t SIZE = 16;
    static_assert(SIZE >= MAX_SLOTS);
    Slot* slots[SIZE];

    FORCE_INLINE Slot*& operator[](uint32_t number) { return slots[number % SIZE]; }
};

// Slots, first in, first out.
struct SlotQueue {
    SlotRing ring;
    uint32_t popped;
    uint32_t pushed;

    FORCE_INLINE bool empty() const { return popped == pushed; }
    FORCE_INLINE Slot& front() { return *ring[popped]; }
    FORCE_INLINE void push(Slot& slot) { ring[pushed++] = &slot; }
    FORCE_INLINE void pop() { ++popped; }
};

// ---------------------------------------------------------------- State

// Those with work, in a ring in the order they take turns. T::next_in_ring links them.
template <typename T>
struct Turns {
    T* next;  // has the next turn
    uint32_t count;

    FORCE_INLINE bool empty() const { return count == 0; }
    // `member` goes behind the one that is next.
    void join(T& member) {
        if (empty()) {
            member.next_in_ring = &member;
            next = &member;
        } else {
            member.next_in_ring = next->next_in_ring;
            next->next_in_ring = &member;
        }
        ++count;
    }
    // Whoever is next leaves.
    void remove_next() {
        T* last = next;
        while (last->next_in_ring != next) {
            last = last->next_in_ring;
        }
        next = next->next_in_ring;
        last->next_in_ring = next;
        --count;
    }
};

struct Channel;

struct Direction {
    SlotQueue released;       // rule 3: in the order sent, so the oldest leaves L1 first
    uint32_t slots_owned;     // rule 5: released, or held by its channels
    Turns<Channel> turns;     // rule 1: of its channels
    Direction* next_in_ring;  // rule 1
};

// Set by share_out() alone (rule 8).
uint32_t slots_per_direction;  // rule 5: a direction's share
uint32_t slots_per_channel;    // rule 6: a channel's share; 0 while one has priority (rule 9)
int32_t max_read_ahead;        // rule 7: packets a channel may start beyond its router's room

struct Channel {
    // Its two ends, set when it opens.
    volatile tt_l1_ptr abi::ChannelEntry* entry;  // shared with the host
    Router router;
    Direction* direction;

    // Its requests.
    const uint8_t* requests_posted;  // modulo 256: its byte of `posted_counts`
    uint32_t requests_taken;         // out of its queue so far, so also the number of the next one there
    // The last one taken. What is left to start of it is source.size, none if 0. The addresses are of its end, so the
    // next packet is that far before them.
    abi::Request request;

    // Its packets, numbered in the order they are started and sent. The router counts those sent.
    uint32_t packets_started;
    uint32_t packets_allowed;  // the router has room for those below this number, when last asked
    SlotRing held;             // the slot of each packet started and not yet sent, at its number

    // Its turns.
    Channel* next_in_ring;  // rule 1
    uint32_t refusals;      // rule 9: how often it was refused a slot since it last started a packet

    uint32_t packets_sent() const { return router.buffer_slot_write_counter.counter; }
    bool holds_no_slot() const { return packets_started == packets_sent(); }
    void ask_router_for_room() { packets_allowed = packets_sent() + router.get_num_free_write_slots(); }
    FORCE_INLINE bool has_work() const { return request.source.size != 0 || *requests_posted != requests_taken % 256; }
    FORCE_INLINE bool within_read_ahead(uint32_t started) const {
        return static_cast<int32_t>(started - packets_allowed) < max_read_ahead;
    }
};

volatile tt_l1_ptr abi::Layout* layout;
uint32_t max_payload;  // of a packet
const tt_l1_ptr routing_l1_info_t* routing_table;

// The routes used lately, each at its node's number modulo CACHED_ROUTES.
struct Route {
    uint32_t node;  // as abi::fabric_node
    PreparedUnicastMap map;
} cached_routes[CACHED_ROUTES];

Slot slots[MAX_SLOTS];
uint32_t total_slots;                   // how many of them fit: abi::Header::staging_slots
Channel channels[abi::MAX_CHANNELS]{};  // one per entry
Direction directions[eth_chan_directions::COUNT];

Turns<Direction> direction_turns;  // rule 1
uint32_t busy_channels;            // how many have work, in all directions
Channel* priority_channel;         // rule 9; null: none

uint32_t open_channels;  // a bit for each, as in abi::Header::active_channels

// A byte for each channel, and all of them as one number, to compare them at once.
union ChannelBytes {
    uint8_t bytes[abi::MAX_CHANNELS];
    uint64_t all;
};
static_assert(sizeof(ChannelBytes) == abi::MAX_CHANNELS && offsetof(abi::Header, posted) % alignof(ChannelBytes) == 0);
ChannelBytes posted_counts;  // how many requests the host has posted, modulo 256, at the last look
ChannelBytes idle_mask;      // 0xFF for a channel that is open and has no work, else 0

// ---------------------------------------------------------------- A packet

// Sends the packet in `slot`, the oldest `channel` holds, to its router.
FORCE_INLINE void send_packet(Channel& channel, const Slot& slot, Router::SendCmdBufsStatus send_bufs_free) {
    // Posted: nothing here waits for a router to have a packet, only for the packet to have left.
    channel.router.retarget_and_send_current_slot</*posted=*/true, /*update_counter=*/false>(
        reinterpret_cast<uintptr_t>(slot.header), slot.packet_bytes, slot.transaction_id, send_bufs_free);
    noc::last_packet_id = slot.transaction_id;
    if (slot.ends_request) {
        // Not before, though its queue entry was free: the host may stop the service once all is consumed.
        channel.entry->consumed = channel.entry->consumed + 1;
    }
}

// Works out the route to `node` from the routing table. Rare, so not inlined into serve().
[[gnu::noinline]] void prepare_route(Route& route, uint32_t node) {
    // Toward another mesh, a packet's route leads to the chip where it leaves this one.
    const uint32_t mesh = node >> 16;
    route.map.prepare(
        mesh == routing_table->my_mesh_id ? static_cast<uint16_t>(node) : routing_table->exit_node_table[mesh],
        routing_table);
    route.node = node;
}

const PreparedUnicastMap& route_to(uint32_t node) {
    Route& route = cached_routes[node % CACHED_ROUTES];
    if (route.node != node) {
        prepare_route(route, node);
    }
    return route.map;
}

// Copies the channel's next request out of its queue. The cache holds nothing older: look_at_host() empties it before
// it sees the count that tells of the request.
void take_request(Channel& channel) {
    const auto* queued = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
        &channel.entry->queue[channel.requests_taken % abi::QUEUE_DEPTH]);
    auto* taken = reinterpret_cast<uint32_t*>(&channel.request);
    constexpr uint32_t WORDS = sizeof(abi::Request) / sizeof(uint32_t);
    uint32_t words[WORDS];
#pragma GCC unroll WORDS
    for (uint32_t i = 0; i < WORDS; ++i) {
        words[i] = queued[i];
    }
#pragma GCC unroll WORDS
    for (uint32_t i = 0; i < WORDS; ++i) {
        taken[i] = words[i];
    }
    ++channel.requests_taken;
    ASSERT(channel.request.source.size != 0 && channel.request.source.size % abi::NOC_ALIGNMENT == 0);
    channel.request.source.addr += channel.request.source.size;
    channel.request.target.addr += channel.request.source.size;
}

// Starts the channel's next packet in `slot`: issues the read of its data, and writes its header long before that
// lands.
FORCE_INLINE void start_packet(Channel& channel, Slot& slot) {
    if (channel.request.source.size == 0) {
        take_request(channel);
    }
    const abi::Source source = channel.request.source;
    const abi::Target& target = channel.request.target;
    const uint32_t payload = source.size < max_payload ? source.size : max_payload;
    const uint32_t remaining = source.size - payload;

    noc::start_read(slot.transaction_id, source.core, source.addr - source.size, slot.data_addr(), payload);
    channel.request.source.size = remaining;

    volatile tt_l1_ptr Header* const header = slot.header;
    const auto dest_addr = Header::HeaderNocAddr::from_core(target.core, target.addr - source.size);
    if (remaining == 0 && target.increment != 0) {
        const auto counter_addr = Header::HeaderNocAddr::from_core(target.counter_core, target.counter_addr);
        header->to_noc_fused_unicast_write_atomic_inc(
            dest_addr, counter_addr, target.increment, /*flush=*/true, payload);
    } else {
        header->to_noc_unicast_write(dest_addr, payload);
    }
    if (slot.node != target.node) {
        header->dst_start_node_id = target.node;
        route_to(target.node).install(header, PreparedUnicastMap::active_words(routing_table));
        slot.node = target.node;
    }
    slot.packet_bytes = HEADER_BYTES + payload;
    slot.ends_request = remaining == 0;

    channel.held[channel.packets_started++] = &slot;
    channel.refusals = 0;
}

// ---------------------------------------------------------------- Which slot

// How many slots `direction` has beyond its share. One without work has no share.
int32_t slots_beyond_share(const Direction& direction) {
    const uint32_t share = direction.turns.empty() ? 0 : slots_per_direction;
    return static_cast<int32_t>(direction.slots_owned - share);
}

// Rule 5: a slot for `channel` when `borrower`, its direction, has none released. Of the directions that have one, the
// lender is the one with most beyond its share, and it lends only what is beyond it unless `channel` holds none. Null:
// not on this visit.
Slot* borrow_slot(Direction& borrower, const Channel& channel) {
    if (!channel.holds_no_slot() && borrower.slots_owned >= slots_per_direction) {
        return nullptr;
    }
    Direction* lender = nullptr;
    int32_t most_beyond_share = channel.holds_no_slot() ? INT32_MIN : 0;
    for (Direction& candidate : directions) {
        if (!candidate.released.empty() && slots_beyond_share(candidate) > most_beyond_share) {
            most_beyond_share = slots_beyond_share(candidate);
            lender = &candidate;
        }
    }
    if (!lender) {
        return nullptr;
    }
    Slot& slot = lender->released.front();
    if (!noc::write_departed(slot.transaction_id)) {
        return nullptr;
    }
    lender->released.pop();
    --lender->slots_owned;
    ++borrower.slots_owned;
    return &slot;
}

// Rule 9: `channel` holds nothing and has found no slot.
void refuse(Channel& channel) {
    if (++channel.refusals >= REFUSALS_BEFORE_PRIORITY && !priority_channel) {
        priority_channel = &channel;
        slots_per_channel = 0;
    }
}

// A slot for the next packet of `channel`, one of the channels of `direction`; null: not on this visit.
FORCE_INLINE Slot* take_slot(Direction& direction, Channel& channel) {
    if (!direction.released.empty()) {
        Slot& slot = direction.released.front();
        if (noc::write_departed(slot.transaction_id)) {  // rule 4
            direction.released.pop();
            return &slot;
        }
    } else if (Slot* slot = borrow_slot(direction, channel)) {
        return slot;
    }
    if (channel.holds_no_slot()) {
        refuse(channel);
    }
    return nullptr;
}

// ---------------------------------------------------------------- Whose turn

// Rule 8. It also ends rule 9: the channel with priority has its slot, or the channels with work have changed.
void share_out() {
    if (direction_turns.empty()) {
        return;
    }
    slots_per_direction = total_slots / direction_turns.count;
    slots_per_channel = (total_slots + busy_channels - 1) / busy_channels;
    // Packets beyond the room hold their slots until the router makes some, even if more channels get work meanwhile.
    // So a channel alone may have half the slots like that. When there are more channels, each may have one, or none
    // once they outnumber half the slots. Together that is always fewer than all.
    const uint32_t half_the_slots = total_slots / 2;
    max_read_ahead = busy_channels == 1 ? half_the_slots : busy_channels <= half_the_slots ? 1 : 0;
    priority_channel = nullptr;
}

// Rule 1: `channel` has got work. It goes behind the next in its direction, and that behind the next direction if it
// had no work.
void join_turns(Channel& channel) {
    Direction& direction = *channel.direction;
    if (direction.turns.empty()) {
        direction_turns.join(direction);
    }
    direction.turns.join(channel);
    ++busy_channels;
    idle_mask.bytes[&channel - channels] = 0;
    share_out();
}

// Rule 1: the next channel of the next direction has nothing left to start or send.
void leave_turns() {
    Direction& direction = *direction_turns.next;
    Channel& channel = *direction.turns.next;
    direction.turns.remove_next();
    if (direction.turns.empty()) {
        direction_turns.remove_next();
    } else {
        direction_turns.next = direction.next_in_ring;
    }
    --busy_channels;
    idle_mask.bytes[&channel - channels] = 0xFF;
    share_out();
}

// ---------------------------------------------------------------- The loop

// Makes `visits` visits to the channels with work; there must be one. Stops at a channel that has nothing left to start
// or send, which is still next, and returns whether it did. Not inlined, so that it has the core's registers to itself.
[[gnu::noinline]] bool serve(uint32_t visits) {
    Direction* direction = direction_turns.next;
    while (visits--) {
        Channel& channel = *direction->turns.next;
        uint32_t packets_sent = channel.packets_sent();
        const uint32_t packets_started = channel.packets_started;
        if (packets_sent == channel.packets_allowed || !channel.within_read_ahead(packets_started)) {
            channel.ask_router_for_room();  // what it last said stops the channel
        }

        // Send the channel's oldest packet, if its data has landed and the router has room.
        if (packets_sent != packets_started && packets_sent != channel.packets_allowed) {
            Slot& slot = *channel.held[packets_sent];
            Router::SendCmdBufsStatus send_bufs_free;
            if (noc::read_landed(slot.transaction_id, send_bufs_free)) {
                send_packet(channel, slot, send_bufs_free);
                direction->released.push(slot);  // the slot keeps this direction's route
                ++packets_sent;
            }
        }
        // Start the channel's next packet, if it may hold another slot and read that far ahead.
        if (channel.has_work()) {
            if (packets_started - packets_sent < slots_per_channel && channel.within_read_ahead(packets_started)) {
                if (Slot* slot = take_slot(*direction, channel)) {
                    start_packet(channel, *slot);
                }
            }
        } else if (packets_sent == packets_started) {
            direction_turns.next = direction;
            return true;
        }
        direction->turns.next = channel.next_in_ring;
        direction = direction->next_in_ring;
    }
    direction_turns.next = direction;
    return false;
}

// ---------------------------------------------------------------- The host

void open_channel(uint32_t index) {
    volatile tt_l1_ptr abi::ChannelEntry& entry = layout->channels[index];
    Channel& channel = channels[index];
    channel = Channel{};
    channel.entry = &entry;
    channel.requests_posted = &posted_counts.bytes[index];
    channel.requests_taken = entry.consumed;
    channel.direction = &directions[entry.direction];

    noc::settle();
#ifdef COMPILE_FOR_DRISC
    constexpr auto core_type = ProgrammableCoreType::DRAM;
#else
    constexpr auto core_type = ProgrammableCoreType::TENSIX;
#endif
    channel.router.init<core_type>(
        /*connected_to_persistent_fabric=*/true,
        entry.router_x,
        entry.router_y,
        entry.slots_base,
        entry.num_slots,
        entry.connection_semaphore_addr,
        entry.connection_info_addr,
        entry.slot_bytes,
        entry.producer_cursor_addr,
        &entry.credits,
        &entry.teardown,
        reinterpret_cast<uint32_t>(&entry.cursor_scratch[0]),
        entry.free_slots_stream,
        /*worker_credits_stream_id, for routers:*/ StreamId{0xFFFFFFFF});
    channel.router.open();
    channel.packets_started = channel.packets_sent();
    channel.ask_router_for_room();
    // The channels share the two buffers, and each send aims them. This sets what all sends have in common, which the
    // first channel to open must do; the others repeat it.
    channel.router.setup_stateful_send_cmd_bufs</*posted=*/true>();
    open_channels |= 1u << index;
    idle_mask.bytes[index] = 0xFF;
}

void close_channel(uint32_t index) {
    noc::settle();  // every packet has left before the router hears of the end
    channels[index].router.close();
    open_channels &= ~(1u << index);
    idle_mask.bytes[index] = 0;
}

// Opens and closes channels to match `active_channels`. One that still has a turn is closed at a later look.
void open_and_close(uint32_t active_channels) {
    for (uint32_t index = 0; index < abi::MAX_CHANNELS; ++index) {
        const uint32_t channel_bit = 1u << index;
        if (active_channels & ~open_channels & channel_bit) {
            open_channel(index);
            if (channels[index].has_work()) {
                join_turns(channels[index]);
            }
        } else if (~active_channels & channel_bit && idle_mask.bytes[index] != 0) {
            close_channel(index);
        }
    }
}

// Sees what the host has written since the last look. Returns false once it has stopped the service.
bool look_at_host() {
    invalidate_l1_cache();
    volatile tt_l1_ptr abi::Header& header = layout->header;
    const uint32_t terminate = header.terminate;
    const uint32_t heartbeat = header.heartbeat;
    // Before the counts: the host sets a channel's count before it makes the channel active.
    const uint32_t active_channels = header.active_channels;
    const ChannelBytes latest_counts = {
        .all = *reinterpret_cast<const volatile tt_l1_ptr uint64_t*>(&header.posted[0])};

    header.heartbeat = heartbeat + 1;
    // New work: counts that have changed, of idle channels. The others see theirs when they start.
    const ChannelBytes new_work = {.all = (latest_counts.all ^ posted_counts.all) & idle_mask.all};
    posted_counts = latest_counts;
    if (new_work.all != 0) {
        for (uint32_t index = 0; index < abi::MAX_CHANNELS; ++index) {
            if (new_work.bytes[index] != 0) {
                join_turns(channels[index]);
            }
        }
    }
    if (active_channels != open_channels) {
        open_and_close(active_channels);
    }
    return terminate == 0;
}

void run() {
    while (look_at_host()) {
        if (priority_channel) {
            // Rule 9: nobody has started since, and now it has the next turn. If it still finds no slot it is
            // refused again, before anybody else can start.
            direction_turns.next = priority_channel->direction;
            priority_channel->direction->turns.next = priority_channel;
            share_out();
        }
        if (!direction_turns.empty()) {
            if (serve(VISITS_PER_LOOK)) {
                leave_turns();
            }
        }
    }
    // The host stops the service once all is consumed, or gives up what is not.
    for (uint32_t index = 0; index < abi::MAX_CHANNELS; ++index) {
        if (open_channels >> index & 1) {
            close_channel(index);
        }
    }
    noc_async_full_barrier();
}

void init(uint32_t layout_addr) {
    layout = reinterpret_cast<volatile tt_l1_ptr abi::Layout*>(layout_addr);
    volatile tt_l1_ptr abi::Header& header = layout->header;

#ifdef COMPILE_FOR_DRISC
    // Metal keeps the routing table on Tensix cores only.
    noc_async_read(
        get_noc_addr(header.routing_table_src_x, header.routing_table_src_y, MEM_TENSIX_ROUTING_TABLE_BASE),
        header.routing_table_addr,
        sizeof(routing_l1_info_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    routing_table = reinterpret_cast<const tt_l1_ptr routing_l1_info_t*>(header.routing_table_addr);
#else
    routing_table = reinterpret_cast<const tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
#endif

    max_payload = header.max_payload;
    for (Route& route : cached_routes) {
        route.node = NO_NODE;
    }

    // All slots start with one direction. It has no work, so no share of them, and the others take them as needed.
    total_slots = header.staging_slots;
    ASSERT(total_slots >= 1 && total_slots <= MAX_SLOTS);
    directions[0].slots_owned = total_slots;
    for (uint32_t i = 0; i < total_slots; ++i) {
        Slot& slot = slots[i];
        slot.header = reinterpret_cast<volatile tt_l1_ptr Header*>(
            header.staging_addr + i * header.staging_stride + HEADER_OFFSET);
        slot.transaction_id = i + 1;
        slot.node = NO_NODE;
        PreparedUnicastMap::init_header(slot.header);
        directions[0].released.push(slot);
    }
}

}  // namespace tt::tt_fabric::host_rdma::service

void kernel_main() {
    tt::tt_fabric::host_rdma::service::init(get_arg_val<uint32_t>(0));
    tt::tt_fabric::host_rdma::service::run();
}
